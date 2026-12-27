# Installing the Qwen MLX engine

On a Mac, `media-transcribe`'s default engine is `qwen-mlx`. It wraps the **`mlx-qwen3-asr`** CLI —
Qwen3-ASR running on Apple Silicon via Apple's MLX framework.

> **Requires an Apple Silicon Mac (M-series).** For an NVIDIA GPU, see
> [INSTALL_QWEN_CUDA.md](INSTALL_QWEN_CUDA.md); for anything else,
> [add an engine](ENGINE_DEVELOPMENT.md).

## 1. Prerequisites

- macOS on Apple Silicon — check with `uname -m` (should print `arm64`)
- `ffmpeg` on PATH: `brew install ffmpeg`
- A Python tool runner: [`uv`](https://docs.astral.sh/uv/) (recommended) or `pipx`

## 2. Install the engine

```bash
# recommended — isolated tool install on a current Python
uv tool install --python 3.12 mlx-qwen3-asr

# with speaker labels (--diarize): adds pyannote + PyTorch
uv tool install --python 3.12 "mlx-qwen3-asr[diarize]"

# or with pipx
pipx install mlx-qwen3-asr
```

> **Use Python 3.12+ for the tool.** On a Python 3.10 tool environment, pip resolves
> an older SciPy build whose binary recent macOS (27) refuses to load, so `--diarize`
> fails on import even though everything is "installed". `media-transcribe --doctor
> --diarize` catches this by actually importing pyannote; the fix is
> `uv tool install --reinstall --python 3.12 "mlx-qwen3-asr[diarize]"`.

Either way `mlx-qwen3-asr` lands on your PATH (typically `~/.local/bin`). Use **0.4.4 or
newer** — it is several times faster than 0.3.x and its diarization runs the newer
pyannote pipeline on the GPU. Upgrade an existing install with
`uv tool upgrade mlx-qwen3-asr` (or the `[diarize]` line above, which also upgrades).

Then let media-transcribe check everything:

```bash
media-transcribe --doctor
```

The first transcription downloads the model (`Qwen/Qwen3-ASR-0.6B` by default) and
caches it; subsequent runs are offline.

## 3. Speaker labels (optional)

`--diarize` uses the gated pyannote pipeline
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1):

1. Install the `[diarize]` extra (above).
2. On Hugging Face, accept that model's terms and create a **read** token.
3. Run once with the token so the pipeline (~30 MB) is downloaded:
   `HF_TOKEN=hf_… media-transcribe short-clip.m4a --diarize`.

Later runs need no token: when none is set and the pipeline is in the Hugging Face cache,
media-transcribe points `mlx-qwen3-asr` at the cached copy (`PYANNOTE_MODEL_ID`). Setting
`PYANNOTE_MODEL_ID` yourself (a model id or a local folder; `~` is expanded) takes
precedence. A Hub mirror set through `HF_ENDPOINT` is used for downloads and by `--doctor`.

## 4. Smoke test through media-transcribe

```bash
media-transcribe path/to/short-clip.m4a --lang zh
cat path/to/transcripts/short-clip.txt
```

## Notes

- **Language:** `media-transcribe` maps common codes to the names the engine expects
  (`zh` → `Chinese`, `en` → `English`); you can also pass a name directly
  (`--lang Chinese`). Default is `zh`; Chinese mixed with English works with `zh`
  (English words stay English).
- **Models:** `--model` takes `0.6b` (default), `1.7b`, the quantized `0.6b-8bit`,
  `1.7b-8bit`, `0.6b-4bit`, `1.7b-4bit` (these need mlx-qwen3-asr ≥ 0.4.3), or any
  Hugging Face id / local path.
- **Japanese / Korean** with `--timestamps`, `--diarize` or `srt`/`vtt`/`tsv` also need
  the aligner's tokenizers: `uv tool install --upgrade "mlx-qwen3-asr[diarize,aligner]"`.
  Chinese and English need nothing extra.
- **Plain runs** invoke the engine with `--stdout-only`, so no intermediate transcript
  files are left behind. **Timed runs** (`--timestamps`, `--diarize`, `srt`/`vtt`/`tsv`)
  request `--output-format json` in a private temp directory, which is removed afterwards.
- **Domain vocabulary:** `--context-file` / `--context` terms are forwarded to bias
  recognition toward names and jargon.
