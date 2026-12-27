"""Qwen3-ASR engine for NVIDIA GPUs, via the official ``qwen-asr`` package.

It runs in this process, so a folder of files loads the model once. Its packages
come with the ``qwen-cuda`` extra and are imported on first use: without them this
module still imports, ``--help`` stays fast, and ``is_available`` says how to
install them.

Audio is cut at quiet points into chunks of about 30 s. With longer chunks the
model is less accurate, and on cross-talk it can repeat itself until it runs out of
tokens; qwen-asr then collapses the loop to one word, so whatever was said after it
disappears without an error. Such chunks are cut smaller and tried again, and a
stretch that still fails is reported on stderr. ``--diarize`` runs get a second
check: speech that pyannote hears but that produced no words is reported too.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

from ..redact import redact
from ..segments import build_segments
from . import hf_cache
from .base import (
    FEATURE_DIARIZE, FEATURE_MODEL, FEATURE_TIMESTAMPS, Check, Engine, Options, Segment,
    register,
)

DEFAULT_MODEL = "Qwen/Qwen3-ASR-1.7B"
ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
MODEL_ALIASES = {"0.6b": "Qwen/Qwen3-ASR-0.6B", "1.7b": "Qwen/Qwen3-ASR-1.7B"}
_MLX_ONLY = {"0.6b-4bit", "0.6b-8bit", "1.7b-4bit", "1.7b-8bit"}
PYANNOTE_PIPELINE = "pyannote/speaker-diarization-community-1"
_PIPELINE_FILES = ("config.yaml", "segmentation/pytorch_model.bin", "embedding/pytorch_model.bin",
                   "plda/plda.npz", "plda/xvec_transform.npz")

INSTALL = ('uv tool install --reinstall --python 3.12 "media-transcribe[qwen-cuda] @ '
           'git+https://github.com/ZONGHAOLISOTA/media-transcribe"')

QWEN_ASR_VERSION = "0.0.6"  # as pinned in pyproject.toml

SAMPLE_RATE = 16000
CHUNK_SEC = 30            # cuts move up to 5 s to a quiet point
RETRY_SEC = 10            # a chunk that ends in a repetition loop is cut to this and retried
MAX_CHARS_PER_SEC = 25    # more text than anyone can say: the model is looping
BATCH_SIZE = 8            # chunks decoded together
MAX_NEW_TOKENS = 1024     # per chunk; speech needs about 100 per 30 s, dense scripts more
DEFAULT_MAX_SPEAKERS = 8  # detection range 1-8, as in qwen-mlx
GAP_SEC = 15.0            # report a stretch this long without words...
GAP_SPEECH_SEC = 10.0     # ...if this much of it is speech

# qwen-asr wants language names and rejects the ones it does not know.
LANGUAGES = {
    "zh": "Chinese", "cmn": "Chinese", "yue": "Cantonese", "en": "English", "ja": "Japanese",
    "ko": "Korean", "ar": "Arabic", "de": "German", "fr": "French", "es": "Spanish",
    "pt": "Portuguese", "id": "Indonesian", "it": "Italian", "ru": "Russian", "th": "Thai",
    "vi": "Vietnamese", "tr": "Turkish", "hi": "Hindi", "ms": "Malay", "nl": "Dutch",
    "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "tl": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian",
    "hu": "Hungarian", "mk": "Macedonian",
}


def device() -> str:
    """The PyTorch device; ``MEDIA_TRANSCRIBE_DEVICE=cuda:1`` picks another GPU."""
    return os.environ.get("MEDIA_TRANSCRIBE_DEVICE") or "cuda:0"


def upstream_language(language: str) -> str:
    code = language.strip().lower().replace("_", "-")
    return LANGUAGES.get(code) or LANGUAGES.get(code.split("-")[0]) or language.strip()


def resolve_model(model: str | None) -> str:
    """Alias -> repo id; "~/..." -> an absolute path; anything else is passed through."""
    if not model:
        return DEFAULT_MODEL
    if model.lower() in _MLX_ONLY:
        raise ValueError(f"model {model!r} only exists for Apple Silicon — use 1.7b or 0.6b")
    if model.startswith("~"):
        return str(Path(model).expanduser())
    return MODEL_ALIASES.get(model.lower(), model)


def join_texts(texts: list[str]) -> str:
    """Join chunk transcripts, with a space unless both sides are CJK text."""
    out = ""
    for text in (t.strip() for t in texts):
        if out and text and (ord(out[-1]) < 0x2E80 or ord(text[0]) < 0x2E80):
            out += " "
        out += text
    return out


def _clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def is_loop(raw: str, seconds: float) -> bool:
    """Did the model get stuck repeating itself in this raw output?"""
    from qwen_asr.inference.utils import detect_and_fix_repetitions

    return (len(raw) > MAX_CHARS_PER_SEC * max(seconds, 1.0)
            or len(detect_and_fix_repetitions(raw)) < len(raw) / 2)


def _transcribe_chunks(model, waves: list, **options) -> tuple[list, list[bool]]:
    """qwen-asr results, and for each chunk whether the model looped.

    The loop only shows in the raw output, which qwen-asr does not return, so its
    inference method is wrapped for the duration of the call.
    """
    raw: list[str] = []
    infer = model._infer_asr

    def record(*args):
        out = infer(*args)
        raw.extend(out)
        return out

    model._infer_asr = record
    try:
        results = model.transcribe([(w, SAMPLE_RATE) for w in waves], **options)
    finally:
        model._infer_asr = infer
    if not len(waves) == len(raw) == len(results):  # pairing them up would drop audio
        raise RuntimeError(f"qwen-asr returned {len(results)} results and {len(raw)} raw outputs "
                           f"for {len(waves)} chunks — is qwen-asr {QWEN_ASR_VERSION} installed?")
    return results, [is_loop(r, len(w) / SAMPLE_RATE) for r, w in zip(raw, waves)]


def _retry(model, chunk, start: float, ask: dict) -> tuple[list, list[tuple[float, float]]]:
    """Transcribe a looping chunk again in smaller pieces.

    Returns ``(start, result)`` parts and the time ranges that are still in doubt:
    pieces that loop again or come back empty, neighbours merged.
    """
    from qwen_asr.inference.utils import split_audio_into_chunks

    pieces = split_audio_into_chunks(chunk, SAMPLE_RATE, RETRY_SEC, search_expand_sec=2.0)
    results, looped = _transcribe_chunks(model, [p for p, _ in pieces], **ask)
    parts, doubtful = [], []
    for (piece, offset), result, loop in zip(pieces, results, looped):
        a, b = start + offset, start + offset + len(piece) / SAMPLE_RATE
        parts.append((a, result))
        if loop or not result.text.strip():
            if doubtful and doubtful[-1][1] == a:
                a = doubtful.pop()[0]
            doubtful.append((a, b))
    return parts, doubtful


def assign_speakers(words: list[dict], turns: list[tuple[float, float, str]]) -> None:
    """Label each word with the turn it overlaps most, else the nearest turn."""
    for w in words if turns else ():
        # Overlap in seconds; negative means a gap, so the nearest turn wins.
        w["speaker"] = max(
            turns, key=lambda t: min(w["end"], t[1]) - max(w["start"], t[0]))[2]


def unheard_speech(words: list[dict], turns: list[tuple[float, float, str]],
                   duration: float) -> list[tuple[float, float]]:
    """Stretches of ``GAP_SEC`` or more without words in which someone is speaking."""
    found, last = [], 0.0
    for start, end in [(w["start"], w["end"]) for w in words] + [(duration, duration)]:
        if start - last >= GAP_SEC:
            speech = sum(max(0.0, min(start, b) - max(last, a)) for a, b, _ in turns)
            if speech >= GAP_SPEECH_SEC:
                found.append((last, start))
        last = max(last, end)
    return found


def _read(wav: Path):
    import soundfile

    audio, rate = soundfile.read(str(wav), dtype="float32")
    if rate != SAMPLE_RATE or audio.ndim != 1:
        raise RuntimeError(f"{wav.name}: expected 16 kHz mono audio")
    return audio


class QwenCudaEngine(Engine):
    name = "qwen-cuda"
    features = frozenset({FEATURE_MODEL, FEATURE_TIMESTAMPS, FEATURE_DIARIZE})
    model_help = "1.7b (default), 0.6b (smaller)"

    def __init__(self) -> None:
        self._asr: dict = {}      # (model, timed) -> loaded model, reused across a batch
        self._pipeline = None

    def is_available(self) -> tuple[bool, str]:
        missing = [m for m in ("torch", "qwen_asr") if importlib.util.find_spec(m) is None]
        if missing:
            return False, (f"{' and '.join(missing)} not installed (needs an NVIDIA GPU, see "
                           f"docs/INSTALL_QWEN_CUDA.md) — install: {INSTALL}")
        try:
            import torch
        except Exception as e:  # noqa: BLE001 - a broken install can raise anything
            return False, f"PyTorch does not load: {redact(str(e))[:300]}"
        if device().startswith("cuda") and not torch.cuda.is_available():
            return False, "PyTorch finds no usable NVIDIA GPU — check nvidia-smi and the driver"
        return True, ""

    def _model(self, repo: str, timed: bool):
        key = (repo, timed)
        if key not in self._asr:
            import torch
            from qwen_asr import Qwen3ASRModel

            load = {"dtype": torch.bfloat16, "device_map": device()}
            aligner = {"forced_aligner": ALIGNER_MODEL, "forced_aligner_kwargs": dict(load)}
            self._asr[key] = Qwen3ASRModel.from_pretrained(
                repo, max_inference_batch_size=BATCH_SIZE, max_new_tokens=MAX_NEW_TOKENS,
                **load, **(aligner if timed else {}))
        return self._asr[key]

    def _recognize(self, wav: Path, audio, *, language: str, context: list[str] | None,
                   options: Options | None, timed: bool) -> tuple[str, list[dict]]:
        """``(text, words)``; ``words`` is empty unless ``timed``."""
        from qwen_asr.inference.utils import split_audio_into_chunks

        model = self._model(resolve_model(options.model if options else None), timed)
        ask = {"context": " ".join(t for t in (context or []) if t).strip(),
               "language": upstream_language(language), "return_time_stamps": timed}
        chunks = split_audio_into_chunks(audio, SAMPLE_RATE, CHUNK_SEC)
        results, looped = _transcribe_chunks(model, [c for c, _ in chunks], **ask)
        parts = []  # (start in seconds, result)
        for (chunk, start), result, loop in zip(chunks, results, looped):
            if not loop:
                parts.append((start, result))
                continue
            retried, doubtful = _retry(model, chunk, start, ask)
            if not any(r.text.strip() for _, r in retried):
                # Nothing at all this time: keep what was heard before the loop.
                retried, doubtful = [(start, result)], [(start, start + len(chunk) / SAMPLE_RATE)]
            parts += retried
            for a, b in doubtful:
                _warn(f"{wav.stem}: words may be missing between {_clock(a)} and {_clock(b)} "
                      "(the model got stuck repeating itself)")
        words = [
            {"text": item.text, "start": start + item.start_time, "end": start + item.end_time}
            for start, result in parts for item in (result.time_stamps or ())
        ] if timed else []
        return join_texts([r.text for _, r in parts]), words

    def transcribe(
        self, wav: Path, *, language: str, context: list[str] | None,
        options: Options | None = None,
    ) -> str:
        text, _ = self._recognize(wav, _read(wav), language=language, context=context,
                                  options=options, timed=False)
        if not text:
            raise RuntimeError(f"no speech recognised in {wav.name}")
        return text

    def transcribe_segments(
        self, wav: Path, *, language: str, context: list[str] | None, options: Options
    ) -> list[Segment]:
        audio = _read(wav)
        text, words = self._recognize(wav, audio, language=language, context=context,
                                      options=options, timed=True)
        if not text:
            raise RuntimeError(f"no speech recognised in {wav.name}")
        if not words:
            raise RuntimeError(
                f"no word timestamps for {wav.name} (the forced aligner may not support this "
                "language); run without --timestamps/--diarize or use --format txt/json")
        if options.diarize:
            turns = self._diarize(audio, options)
            for a, b in unheard_speech(words, turns, len(audio) / SAMPLE_RATE):
                _warn(f"{wav.stem}: no words between {_clock(a)} and {_clock(b)}, but someone is "
                      "speaking there")
            assign_speakers(words, turns)
        return build_segments(text, words)

    def _diarize(self, audio, options: Options) -> list[tuple[float, float, str]]:
        """``(start, end, speaker)`` turns, one speaker at a time."""
        import torch

        if self._pipeline is None:
            os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")  # no usage telemetry
            from pyannote.audio import Pipeline

            source = _pipeline_source()
            pipeline = Pipeline.from_pretrained(source, token=hf_cache.token() or None)
            if pipeline is None:
                raise RuntimeError(f"could not load {source} — run media-transcribe "
                                   "--doctor --diarize")
            self._pipeline = pipeline.to(torch.device(device()))
        if options.num_speakers is not None:
            counts = {"num_speakers": options.num_speakers}
        else:
            low = options.min_speakers or 1
            # "At least N" must stay open-ended when N reaches the default maximum.
            high = options.max_speakers or (DEFAULT_MAX_SPEAKERS if low < DEFAULT_MAX_SPEAKERS
                                            else low + DEFAULT_MAX_SPEAKERS)
            counts = {"min_speakers": low, "max_speakers": high}
        out = self._pipeline(
            {"waveform": torch.from_numpy(audio)[None], "sample_rate": SAMPLE_RATE}, **counts)
        return [(turn.start, turn.end, speaker) for turn, _, speaker
                in out.exclusive_speaker_diarization.itertracks(yield_label=True)]

    def doctor(self, options: Options, *, language: str | None = None,
               timed: bool = False) -> list[Check]:
        ok, reason = self.is_available()
        if not ok:
            return [Check("fail", f"engine {self.name}", reason)]
        checks = [_gpu_check(options.model), _import_check("qwen_asr", "fail"),
                  _import_check("pyannote.audio", "fail" if options.diarize else "warn")]
        if language and upstream_language(language) not in LANGUAGES.values():
            checks.append(Check("fail", "language", f"{language!r} is not supported — use one of: "
                                + ", ".join(sorted(LANGUAGES))))
        checks.append(_model_check(options.model))
        checks.append(_cached_check(ALIGNER_MODEL, "timestamp model",
                                    "the first --timestamps / --diarize / srt run"))
        checks.append(_diarization_check(options.diarize))
        return checks


def _gpu_check(model: str | None) -> Check:
    import torch

    if not device().startswith("cuda"):
        return Check("warn", "device", f"{device()} (MEDIA_TRANSCRIBE_DEVICE) — only NVIDIA GPUs "
                     "are tested")
    free, total = torch.cuda.mem_get_info(device())
    detail = (f"{torch.cuda.get_device_name(device())}, {free / 1e9:.0f} of {total / 1e9:.0f} GB "
              f"free (torch {torch.__version__})")
    # Measured on a 10-minute meeting with --diarize: 9.8 GB with 1.7B, 7.2 GB with 0.6B.
    small = (model or "").lower() in ("0.6b", MODEL_ALIASES["0.6b"].lower())
    if free < (7.5e9 if small else 10e9):
        return Check("warn", "GPU", f"{detail} — may be too little"
                     + ("" if small else "; --model 0.6b needs less"))
    return Check("ok", "GPU", detail)


def _import_check(module: str, level: str) -> Check:
    """Actually import ``module``: installed is not enough."""
    os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")
    try:
        importlib.import_module(module)
    except Exception as e:  # noqa: BLE001
        return Check(level, module, f"import fails: {' '.join(redact(str(e)).split())[:200]} — "
                     f"reinstall: {INSTALL}")
    return Check("ok", module, "import works")


def _has_weights(snap: Path) -> bool:
    """A cached Qwen model with its config and all weight files (an interrupted download lacks some)."""
    index = snap / "model.safetensors.index.json"
    if index.is_file():
        weights = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    else:
        weights = {"model.safetensors"}
    return all((snap / name).is_file() for name in ("config.json", *weights))


def _cached_check(repo: str, label: str, when: str) -> Check:
    snap = hf_cache.snapshot(repo)
    if snap is None:
        return Check("warn", label, f"{repo} not downloaded yet — {when} downloads it")
    # Other repos may lay out their files differently, so only Qwen's are checked.
    if repo in (*MODEL_ALIASES.values(), ALIGNER_MODEL) and not _has_weights(snap):
        return Check("warn", label, f"{repo} is only partly downloaded — {when} completes it")
    return Check("ok", label, f"{repo} (downloaded)")


def _model_check(model: str | None) -> Check:
    """Will ``--model`` resolve: a local model folder, a known alias, or a Hub id?"""
    try:
        repo = resolve_model(model)
    except ValueError as e:
        return Check("fail", "model", str(e))
    folder = Path(repo)
    if folder.exists():
        if (folder / "config.json").is_file():
            return Check("ok", "model", f"{repo} (local folder)")
        return Check("fail", "model", f"{repo}: not a model folder (no config.json) — check --model")
    if repo.startswith(("/", "./", "../")):
        return Check("fail", "model", f"{repo}: path not found — check --model")
    if "/" not in repo:
        return Check("fail", "model", f"unknown model {repo!r} — use {', '.join(MODEL_ALIASES)}, a "
                     "Hugging Face id (org/name) or a local folder")
    return _cached_check(repo, "model", "the first run")


def _pipeline_id() -> str:
    return os.environ.get("PYANNOTE_MODEL_ID") or PYANNOTE_PIPELINE


def _cached_pipeline(repo_id: str) -> Path | None:
    """A cached snapshot that can load: an interrupted download lacks some of the files."""
    snap = hf_cache.snapshot(repo_id)
    needed = _PIPELINE_FILES if repo_id == PYANNOTE_PIPELINE else ("config.yaml",)
    return snap if snap is not None and all((snap / f).is_file() for f in needed) else None


def _pipeline_source() -> str:
    """What pyannote should load: without a token, the cached copy of the gated pipeline."""
    source = _pipeline_id()
    if source.startswith("~"):
        return str(Path(source).expanduser())
    if not hf_cache.token() and not Path(source).is_dir():
        snap = _cached_pipeline(source)
        if snap:
            return str(snap)
    return source


def _diarization_check(requested: bool) -> Check:
    """Can --diarize load its pyannote pipeline (local folder, cached copy, or token)?"""
    level, label = ("fail" if requested else "warn"), "diarization model"
    source = _pipeline_id()
    folder = Path(source).expanduser()
    if folder.is_dir():
        good = (folder / "config.yaml").is_file()
        return Check("ok" if good else level, label, f"local pipeline {source}" if good else
                     f"{source}: no config.yaml — check PYANNOTE_MODEL_ID")
    if source.startswith(("/", "./", "../", "~")):
        return Check(level, label, f"{source}: folder not found — check PYANNOTE_MODEL_ID")
    if _cached_pipeline(source):
        return Check("ok", label, f"{source} (downloaded)")
    page = f"https://huggingface.co/{source}"
    token, origin = hf_cache.token_source()
    if not token:
        return Check(level, label, f"{source} not downloaded — needed only for --diarize: accept "
                     f"the terms at {page}, then run once with HF_TOKEN=<your token>")
    status, detail = hf_cache.check_access(source, "config.yaml", token)
    if status == "ok":
        return Check("ok", label, f"{source}: token accepted ({origin}); the first --diarize run "
                     "downloads it")
    return Check(level, label, f"{source}: {detail} ({origin}) — accept the terms at {page} with "
                 "that account, or use another token")


register(QwenCudaEngine())
