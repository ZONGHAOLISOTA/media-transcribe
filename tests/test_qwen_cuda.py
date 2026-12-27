"""The NVIDIA engine, without torch, qwen-asr or a GPU: those are replaced by small fakes."""
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from media_transcribe.engines import available_engines, hf_cache, qwen_cuda
from media_transcribe.engines.base import Options

RATE = qwen_cuda.SAMPLE_RATE
LOOP = "然后，" * 500


@pytest.fixture(autouse=True)
def fake_qwen_asr(monkeypatch):
    """The two qwen-asr helpers the engine uses."""
    def split(wave, rate, seconds, search_expand_sec=5.0):
        size = int(seconds * rate)
        return [(wave[i:i + size], i / rate) for i in range(0, len(wave), size)]

    utils = ModuleType("qwen_asr.inference.utils")
    utils.split_audio_into_chunks = split
    utils.detect_and_fix_repetitions = lambda text: re.sub(r"(.{1,20}?)\1{19,}", r"\1", text)
    for name in ("qwen_asr", "qwen_asr.inference"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", utils)


class _FakeModel:
    """Loops on any chunk longer than ``limit`` seconds, like the real model on cross-talk."""

    def __init__(self, limit=99):
        self.limit, self.sizes, self.asked = limit, [], []

    def _infer_asr(self, waves):
        self.sizes += [len(w) / RATE for w in waves]
        return [LOOP if len(w) > self.limit * RATE else f"t{len(self.sizes) - len(waves) + i}."
                for i, w in enumerate(waves)]

    def transcribe(self, audio, **asked):
        self.asked.append(asked)
        raw = self._infer_asr([w for w, _ in audio])
        word = SimpleNamespace(text="t", start_time=1.0, end_time=2.0)
        return [SimpleNamespace(text="然后，" if r == LOOP else r,
                                time_stamps=[word] if asked["return_time_stamps"] else None)
                for r in raw]


def _engine(monkeypatch, model, seconds, turns=()):
    engine = qwen_cuda.QwenCudaEngine()
    monkeypatch.setattr(engine, "_model", lambda repo, timed: model)
    monkeypatch.setattr(engine, "_diarize", lambda audio, options: list(turns))
    monkeypatch.setattr(qwen_cuda, "_read", lambda wav: bytes(int(seconds * RATE)))
    return engine


def _plain(engine, language="zh", context=None):
    return engine.transcribe(Path("a.wav"), language=language, context=context)


def test_is_registered_as_a_builtin():
    assert "qwen-cuda" in available_engines()


@pytest.mark.parametrize("given,expected", [
    (None, "Qwen/Qwen3-ASR-1.7B"),
    ("0.6B", "Qwen/Qwen3-ASR-0.6B"),
    ("someone/custom-asr", "someone/custom-asr"),
    ("~/models/asr", str(Path("~/models/asr").expanduser())),
])
def test_model_aliases(given, expected):
    assert qwen_cuda.resolve_model(given) == expected


def test_quantized_mlx_models_are_refused_with_a_hint():
    with pytest.raises(ValueError, match="Apple Silicon"):
        qwen_cuda.resolve_model("1.7b-8bit")


@pytest.mark.parametrize("code,name", [
    ("zh", "Chinese"), ("zh_CN", "Chinese"), ("en-GB", "English"), ("Chinese", "Chinese"),
])
def test_language_codes_sent_upstream(code, name):
    assert qwen_cuda.upstream_language(code) == name


def test_long_audio_is_cut_into_short_chunks(monkeypatch):
    model = _FakeModel()
    _plain(_engine(monkeypatch, model, seconds=100))
    assert model.sizes == [30, 30, 30, 10]


def test_language_and_context_reach_the_model(monkeypatch):
    model = _FakeModel()
    _plain(_engine(monkeypatch, model, seconds=5), language="en", context=["GPU", "", "LoRA"])
    assert model.asked == [{"context": "GPU LoRA", "language": "English",
                            "return_time_stamps": False}]


def test_a_looping_chunk_is_cut_smaller_and_retried(monkeypatch, capsys):
    model = _FakeModel(limit=15)
    text = _plain(_engine(monkeypatch, model, seconds=28))
    assert model.sizes == [28, 10, 10, 8]
    assert text == "t1. t2. t3."                    # nothing of the loop is left
    assert capsys.readouterr().err == ""


def test_only_the_looping_chunk_is_retried_and_order_is_kept(monkeypatch):
    model = _FakeModel(limit=25)
    # 30 s loops and is retried; the 20 s tail is fine.
    segments = _engine(monkeypatch, model, seconds=50).transcribe_segments(
        Path("a.wav"), language="en", context=None, options=Options(timestamps=True))
    assert model.sizes == [30, 20, 10, 10, 10]
    assert [s.start for s in segments] == [1, 11, 21, 31]


def test_speech_that_stays_lost_is_reported(monkeypatch, capsys):
    _plain(_engine(monkeypatch, _FakeModel(limit=1), seconds=65))
    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == 3                                        # one per chunk, not per piece
    assert warnings[0].startswith("warning: a: words may be missing between 00:00:00 and 00:00:30")
    assert "between 00:01:00 and 00:01:05" in warnings[2]


class _ScriptedModel(_FakeModel):
    """Returns the given raw outputs, one list per call."""

    def __init__(self, *outputs):
        super().__init__()
        self.outputs = list(outputs)

    def _infer_asr(self, waves):
        return self.outputs.pop(0)

    def transcribe(self, audio, **asked):
        raw = self._infer_asr([w for w, _ in audio])
        clean = sys.modules["qwen_asr.inference.utils"].detect_and_fix_repetitions
        return [SimpleNamespace(text=clean(r), time_stamps=None) for r in raw]


def test_text_before_a_loop_survives_a_retry_that_hears_nothing(monkeypatch, capsys):
    model = _ScriptedModel(["A proper intro." + LOOP, "The end."], ["", "", ""])
    text = _plain(_engine(monkeypatch, model, seconds=45))
    assert text.startswith("A proper intro.") and text.endswith("The end.")
    assert "between 00:00:00 and 00:00:30" in capsys.readouterr().err


def test_a_retry_that_is_partly_empty_is_reported(monkeypatch, capsys):
    model = _ScriptedModel(["Intro." + LOOP, "The end."], ["", "", "Middle part."])
    assert _plain(_engine(monkeypatch, model, seconds=45)) == "Middle part. The end."
    assert "between 00:00:00 and 00:00:20" in capsys.readouterr().err


@pytest.mark.parametrize("outputs,results", [(0, 1), (2, 1), (1, 2)])
def test_a_changed_qwen_asr_fails_loudly(monkeypatch, outputs, results):
    # If it stops calling the wrapped method, or splits audio itself, pairing would drop audio.
    model = _FakeModel()

    def transcribe(audio, **asked):
        if outputs:
            model._infer_asr([b"x"] * outputs)
        return [SimpleNamespace(text="text", time_stamps=None)] * results
    monkeypatch.setattr(model, "transcribe", transcribe)
    with pytest.raises(RuntimeError, match="is qwen-asr 0.0.6 installed"):
        _plain(_engine(monkeypatch, model, seconds=5))


def test_the_wrapped_method_is_restored_after_an_error(monkeypatch):
    model = _FakeModel()
    before = model._infer_asr
    monkeypatch.setattr(model, "transcribe", lambda audio, **asked: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _plain(_engine(monkeypatch, model, seconds=5))
    assert model._infer_asr == before


@pytest.mark.parametrize("raw,seconds,expected", [
    (LOOP, 30, True),
    ("word " * 400, 30, True),                      # 67 characters a second
    ("对对对对，我觉得可以。" * 3, 10, False),        # people do repeat themselves
    ("I think that is right. " * 2, 5, False),
    ("", 10, False),
])
def test_loop_detection(raw, seconds, expected):
    assert qwen_cuda.is_loop(raw, seconds) is expected


def test_chunks_join_with_a_space_only_around_latin_text():
    assert qwen_cuda.join_texts(["你好。", "", "再见。"]) == "你好。再见。"
    assert qwen_cuda.join_texts(["The end.", "Next."]) == "The end. Next."
    assert qwen_cuda.join_texts(["好的 OK", "我们开始"]) == "好的 OK 我们开始"


def test_words_get_the_speaker_they_overlap_most():
    words = [{"start": 0.1, "end": 0.4}, {"start": 1.1, "end": 1.1}, {"start": 1.9, "end": 2.6}]
    qwen_cuda.assign_speakers(words, [(0, 1, "A"), (2, 3, "B")])
    assert [w["speaker"] for w in words] == ["A", "A", "B"]
    qwen_cuda.assign_speakers(bare := [{"start": 0, "end": 1}], [])
    assert "speaker" not in bare[0]


def test_speech_without_words_is_found():
    words = [{"start": 0, "end": 5}, {"start": 40, "end": 45}]
    talk = [(0.0, 5.0, "A"), (10.0, 22.0, "B"), (40.0, 90.0, "A")]
    assert qwen_cuda.unheard_speech(words, talk, 90) == [(5, 40), (45, 90)]
    quiet = [(0.0, 5.0, "A"), (10.0, 14.0, "B"), (40.0, 46.0, "A")]
    assert qwen_cuda.unheard_speech(words, quiet, 90) == []


def test_diarized_runs_report_speech_without_words(monkeypatch, capsys):
    engine = _engine(monkeypatch, _FakeModel(), seconds=28, turns=[(0.0, 28.0, "A")])
    segments = engine.transcribe_segments(Path("a.wav"), language="zh", context=None,
                                          options=Options(diarize=True))
    assert [s.speaker for s in segments] == ["A"]
    assert "a: no words between 00:00:02 and 00:00:28" in capsys.readouterr().err


def test_empty_result_is_an_error(monkeypatch):
    with pytest.raises(RuntimeError, match="no speech recognised in a.wav"):
        _plain(_engine(monkeypatch, _ScriptedModel([" "]), seconds=5))


def test_missing_packages_come_with_the_install_command(monkeypatch):
    monkeypatch.setattr(qwen_cuda.importlib.util, "find_spec", lambda name: None)
    ok, reason = qwen_cuda.QwenCudaEngine().is_available()
    assert not ok and "torch and qwen_asr" in reason and "media-transcribe[qwen-cuda]" in reason
    check = qwen_cuda.QwenCudaEngine().doctor(Options())
    assert [(c.label, c.status) for c in check] == [("engine qwen-cuda", "fail")]


@pytest.mark.parametrize("cuda,ok", [(True, True), (False, False)])
def test_needs_a_usable_gpu(monkeypatch, cuda, ok):
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: cuda)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(qwen_cuda.importlib.util, "find_spec", lambda name: object())
    monkeypatch.delenv("MEDIA_TRANSCRIBE_DEVICE", raising=False)
    assert qwen_cuda.QwenCudaEngine().is_available()[0] is ok


@pytest.mark.parametrize("free_gb,model,status,hint", [
    (80, None, "ok", False), (9, None, "warn", True), (9, "0.6B", "ok", False),
    (5, "0.6b", "warn", False),
])
def test_gpu_memory_check_depends_on_the_model(monkeypatch, free_gb, model, status, hint):
    torch = ModuleType("torch")
    torch.__version__ = "2"
    torch.cuda = SimpleNamespace(mem_get_info=lambda d: (free_gb * 1e9, 96e9),
                                 get_device_name=lambda d: "GPU")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delenv("MEDIA_TRANSCRIBE_DEVICE", raising=False)
    check = qwen_cuda._gpu_check(model)
    assert (check.status, "--model 0.6b" in check.detail) == (status, hint)


def test_model_check(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    assert qwen_cuda._model_check(None).status == "warn"                      # not downloaded
    assert qwen_cuda._model_check("1.7b-4bit").status == "fail"               # MLX only
    assert qwen_cuda._model_check("1.7bb").status == "fail"                   # typo
    assert qwen_cuda._model_check("./nope").status == "fail"
    (tmp_path / "model").mkdir()
    assert qwen_cuda._model_check(str(tmp_path / "model")).status == "fail"   # no config.json
    (tmp_path / "model" / "config.json").write_text("{}", encoding="utf-8")
    assert qwen_cuda._model_check(str(tmp_path / "model")).status == "ok"


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """An empty Hugging Face cache and no token."""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "no-token-file"))
    for var in (*hf_cache.TOKEN_VARS, "PYANNOTE_MODEL_ID"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


def _cache(hub: Path, repo: str, *files: str) -> Path:
    base = hub / ("models--" + repo.replace("/", "--"))
    snap = base / "snapshots" / "abc"
    snap.mkdir(parents=True, exist_ok=True)
    for name in files:
        (snap / name).parent.mkdir(parents=True, exist_ok=True)
        (snap / name).write_text("x", encoding="utf-8")
    (base / "refs").mkdir(exist_ok=True)
    (base / "refs" / "main").write_text("abc", encoding="utf-8")
    return snap


def test_partly_downloaded_models_are_not_reported_as_ready(hub):
    big, small = "Qwen/Qwen3-ASR-1.7B", "Qwen/Qwen3-ASR-0.6B"

    def status(name):
        check = qwen_cuda._model_check(name)
        return check.status, "partly" in check.detail
    assert status("0.6b") == ("warn", False)                         # nothing there
    _cache(hub, small)
    assert status("0.6b") == ("warn", True)                          # an empty folder
    _cache(hub, small, "config.json", "model.safetensors")
    assert status("0.6b") == ("ok", False)
    snap = _cache(hub, big, "config.json", "one.safetensors")
    (snap / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}', encoding="utf-8")
    assert status("1.7b") == ("warn", True)                          # the second shard is missing
    _cache(hub, big, "two.safetensors")
    assert status("1.7b") == ("ok", False)
    _cache(hub, "someone/other-layout")
    assert status("someone/other-layout") == ("ok", False)           # not ours to judge


def test_cached_pipeline_is_used_without_a_token(hub, monkeypatch):
    repo = qwen_cuda.PYANNOTE_PIPELINE
    assert qwen_cuda._pipeline_source() == repo
    assert qwen_cuda._diarization_check(True).status == "fail"
    assert qwen_cuda._diarization_check(False).status == "warn"
    _cache(hub, repo, "config.yaml", "segmentation/pytorch_model.bin")   # interrupted download
    assert qwen_cuda._pipeline_source() == repo
    assert qwen_cuda._diarization_check(True).status == "fail"
    snap = _cache(hub, repo, *qwen_cuda._PIPELINE_FILES)
    assert qwen_cuda._pipeline_source() == str(snap)
    assert qwen_cuda._diarization_check(True).status == "ok"
    monkeypatch.setenv("HF_TOKEN", "hf_abc")
    assert qwen_cuda._pipeline_source() == repo


@pytest.mark.parametrize("answer,status", [("ok", "ok"), ("denied", "fail"), ("error", "fail")])
def test_token_is_checked_before_the_first_download(hub, monkeypatch, answer, status):
    monkeypatch.setenv("HF_TOKEN", "hf_SECRETSECRET")
    monkeypatch.setattr(hf_cache, "check_access", lambda *a: (answer, "detail"))
    check = qwen_cuda._diarization_check(True)
    assert check.status == status and "SECRET" not in check.detail
