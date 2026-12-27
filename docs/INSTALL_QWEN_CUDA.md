# Installing the Qwen CUDA engine (NVIDIA GPUs)

`qwen-cuda` runs Qwen3-ASR on an NVIDIA GPU through the official
[`qwen-asr`](https://github.com/QwenLM/Qwen3-ASR) package. It is the default engine on
Linux and has the same features as `qwen-mlx` on a Mac: model choice, timestamps and
speaker labels.

## 1. Prerequisites

- Linux with an NVIDIA GPU and a recent driver — `nvidia-smi` should list the GPU
- about 10 GB of free GPU memory for the default model with speaker labels
  (7 GB with `--model 0.6b`)
- about 13 GB of disk — 6.5 GB of packages and 6 GB of models — plus some room for uv's
  download cache
- `ffmpeg` on PATH: `sudo apt install ffmpeg`
- `git` and [`uv`](https://docs.astral.sh/uv/)

## 2. Install

The engine's packages are an optional extra of `media-transcribe`, so one command
installs both:

```bash
uv tool install --python 3.12 "media-transcribe[qwen-cuda] @ git+https://github.com/ZONGHAOLISOTA/media-transcribe"
media-transcribe --doctor
```

If the shell does not find `media-transcribe`, run `uv tool update-shell` and open a new
terminal. `uv tool upgrade media-transcribe` updates everything and keeps the extra.

Models are downloaded when they are first needed and then cached: `Qwen/Qwen3-ASR-1.7B`
(4.7 GB) on the first run, the 1.8 GB timestamp model on the first `--timestamps`,
`--diarize` or `srt` run. Once the ones you use are there, `HF_HUB_OFFLINE=1` keeps runs
from contacting Hugging Face at all.

> **Coming from the separate `media-transcribe-qwen-cuda` package?** Run the command above
> with `--reinstall`. It replaces that setup, and the old folder can be deleted. Until then
> the built-in engine is used and `--doctor` warns that the old package is still there.

## 3. Speaker labels (optional)

The packages for `--diarize` are already included. The pyannote pipeline
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
is gated, so once:

1. Accept that model's terms on Hugging Face and create a **read** token.
2. Run with the token so the pipeline (~30 MB) is downloaded:
   `HF_TOKEN=hf_… media-transcribe short-clip.m4a --diarize`.

Later runs need no token. `media-transcribe --doctor --diarize` checks this step.

## Notes

- **Models:** `--model` takes `1.7b` (default), `0.6b`, or any Hugging Face id / local path
  that qwen-asr can load. The quantized `-4bit` / `-8bit` models exist only for Apple
  Silicon. [EVALUATION.md](EVALUATION.md) compares the two sizes.
- **Warnings about missing words:** on heavy cross-talk the model can get stuck repeating
  itself. The engine then retries that part in smaller pieces. If words may still be
  missing, or if someone is speaking where there is no text (`--diarize` only), it prints
  the file and the time range:
  `warning: meeting: words may be missing between 00:12:30 and 00:13:00 (…)`.
- **Several GPUs:** `MEDIA_TRANSCRIBE_DEVICE=cuda:1` picks another one.
- **Languages:** the 30 languages of Qwen3-ASR. Word times, and so `--timestamps`,
  `--diarize` and subtitles, work for the languages its forced aligner supports, among
  them Chinese, English, Japanese and Korean.
- **Tested with** (December 2026): Python 3.12, qwen-asr 0.0.6, transformers 4.57.6,
  torch 2.16.0 (CUDA 13.2), pyannote.audio 4.2.0, driver 595, RTX PRO 6000 Blackwell. If a
  newer package breaks the engine, pin it, for example `--with "torch==2.16.0"`.
