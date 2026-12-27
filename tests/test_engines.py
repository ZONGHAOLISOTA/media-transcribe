import json
import subprocess
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from media_transcribe import doctor, engines
from media_transcribe.engines import base, hf_cache, qwen_cuda, qwen_mlx
from media_transcribe.engines.base import (
    Engine, Options, available_engines, default_engine, get_engine, register,
)


class _FakeEngine(Engine):
    name = "fake-test"

    def is_available(self):
        return True, ""

    def transcribe(self, wav, *, language, context):
        return "fake text。"


def test_builtin_qwen_is_registered():
    assert "qwen-mlx" in available_engines()


def test_register_and_get():
    register(_FakeEngine())
    eng = get_engine("fake-test")
    assert eng.transcribe(Path("x.wav"), language="zh", context=None) == "fake text。"


def test_unknown_engine_raises():
    with pytest.raises(KeyError):
        get_engine("does-not-exist-xyz")


@pytest.mark.parametrize("platform,name", [
    ("darwin", "qwen-mlx"), ("linux", "qwen-cuda"), ("win32", "qwen-cuda"),
])
def test_default_engine_follows_the_platform(monkeypatch, platform, name):
    monkeypatch.setattr(base.sys, "platform", platform)
    assert default_engine() == name and name in available_engines()


def test_a_plugin_that_fails_to_load_says_why(monkeypatch):
    class _Broken:
        name = "broken-plugin"

        def load(self):
            raise ImportError("no module x, token hf_SECRETSECRET")
    monkeypatch.setattr(base, "_PLUGIN_PROBLEMS", {})
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: [_Broken()])
    engines._load_entry_points()                                    # must not raise
    with pytest.raises(KeyError, match="could not be loaded: ImportError: no module x") as e:
        get_engine("broken-plugin")
    assert "SECRET" not in str(e.value)


@pytest.mark.parametrize("entry_point", ["qwen-cuda", "another-name"])
def test_a_plugin_cannot_replace_a_builtin_engine(monkeypatch, entry_point):
    # e.g. a package from before the engine was built in, still installed after an upgrade
    class _Old(_FakeEngine):
        name = "qwen-cuda"

    loaded = []
    plugin = SimpleNamespace(name=entry_point, load=lambda: loaded.append(1) or _Old,
                             dist=SimpleNamespace(name="old-package"))
    monkeypatch.setattr(base, "_PLUGIN_PROBLEMS", {})
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: [plugin])
    engines._load_entry_points()
    assert isinstance(get_engine("qwen-cuda"), qwen_cuda.QwenCudaEngine)
    assert bool(loaded) is (entry_point != "qwen-cuda")             # its code does not even run
    warning = [c for c in doctor.collect("qwen-cuda", Options()) if "old-package" in c.detail]
    assert [(c.status, c.label) for c in warning] == [("warn", "engine qwen-cuda")]


@pytest.mark.parametrize("platform,hint", [
    ("darwin", 'uv tool install --python 3.12 "mlx-qwen3-asr[diarize]"'),
    ("linux", "--engine qwen-cuda"),                                # e.g. a config from a Mac
])
def test_missing_mlx_engine_names_the_right_fix(monkeypatch, platform, hint):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(qwen_mlx.shutil, "which", lambda name: None)
    engine = qwen_mlx.QwenMlxEngine()
    ok, reason = engine.is_available()
    assert not ok and reason.startswith("mlx-qwen3-asr not found") and hint in reason
    assert hint in engine.doctor(Options())[0].detail


def test_options_report_requested_features():
    assert Options().requested_features() == set()
    assert Options(model="1.7b", diarize=True).requested_features() == {"model", "diarize"}


@pytest.mark.parametrize("given,expected", [
    (None, "Qwen/Qwen3-ASR-0.6B"),
    ("1.7b", "Qwen/Qwen3-ASR-1.7B"),
    ("1.7B-8bit", "moona3k/mlx-qwen3-asr-1.7b-8bit"),
    ("someone/custom-asr", "someone/custom-asr"),
])
def test_model_aliases(given, expected):
    assert qwen_mlx.resolve_model(given) == expected


class _FakeRun:
    """Stands in for subprocess.run; records commands, fakes mlx-qwen3-asr output."""

    def __init__(self, stdout="转写结果。", payload=None):
        self.calls, self.envs = [], []
        self.stdout, self.payload = stdout, payload

    def __call__(self, cmd, capture_output, text, env=None, **kw):
        self.calls.append(cmd)
        self.envs.append(env)
        if self.payload is not None and "--output-dir" in cmd:
            out = Path(cmd[cmd.index("--output-dir") + 1]) / (Path(cmd[-1]).stem + ".json")
            out.write_text(json.dumps(self.payload), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout=self.stdout, stderr="")


def test_plain_transcribe_pins_default_model(monkeypatch):
    fake = _FakeRun()
    monkeypatch.setattr(qwen_mlx.subprocess, "run", fake)
    out = qwen_mlx.QwenMlxEngine().transcribe(Path("a.wav"), language="zh", context=["数据"])
    assert out == "转写结果。"
    cmd = fake.calls[0]
    assert cmd[cmd.index("--model") + 1] == "Qwen/Qwen3-ASR-0.6B"
    assert cmd[cmd.index("--language") + 1] == "Chinese"
    assert "--stdout-only" in cmd and "--context=数据" in cmd


def test_segments_mode_builds_speaker_segments(monkeypatch, tmp_path):
    payload = {
        "text": "你好。你好呀。",
        "segments": [
            {"text": "你", "start": 0.0, "end": 0.3, "speaker": "SPEAKER_00"},
            {"text": "好", "start": 0.3, "end": 0.8, "speaker": "SPEAKER_00"},
            {"text": "你", "start": 1.0, "end": 1.3, "speaker": "SPEAKER_01"},
            {"text": "好", "start": 1.3, "end": 1.6, "speaker": "SPEAKER_01"},
            {"text": "呀", "start": 1.6, "end": 1.9, "speaker": "SPEAKER_01"},
        ],
    }
    fake = _FakeRun(payload=payload)
    monkeypatch.setattr(qwen_mlx.subprocess, "run", fake)
    monkeypatch.setattr(qwen_mlx, "_diarization_env", lambda: None)
    opts = Options(model="1.7b", diarize=True, num_speakers=2)
    segs = qwen_mlx.QwenMlxEngine().transcribe_segments(
        tmp_path / "a.wav", language="zh", context=None, options=opts)
    assert [(s.speaker, s.text) for s in segs] == [("SPEAKER_00", "你好。"),
                                                   ("SPEAKER_01", "你好呀。")]
    cmd = fake.calls[0]
    for flag in ("--timestamps", "--diarize"):
        assert flag in cmd
    assert cmd[cmd.index("--num-speakers") + 1] == "2"
    assert cmd[cmd.index("--model") + 1] == "Qwen/Qwen3-ASR-1.7B"
    assert "--min-speakers" not in cmd


def test_timed_run_without_word_timings_fails_clearly(monkeypatch, tmp_path):
    monkeypatch.setattr(qwen_mlx.subprocess, "run", _FakeRun(payload={"text": "只有文字。"}))
    with pytest.raises(RuntimeError, match="no word timestamps"):
        qwen_mlx.QwenMlxEngine().transcribe_segments(
            tmp_path / "a.wav", language="zh", context=None, options=Options(timestamps=True))


@pytest.mark.parametrize("min_speakers,expected_max", [(3, None), (8, "16"), (9, "17")])
def test_min_speakers_keeps_detection_open(monkeypatch, tmp_path, min_speakers, expected_max):
    # "At least N" must not become "exactly N" via upstream's default max of 8.
    payload = {"text": "好。", "segments": [{"text": "好", "start": 0, "end": .5, "speaker": "S"}]}
    fake = _FakeRun(payload=payload)
    monkeypatch.setattr(qwen_mlx.subprocess, "run", fake)
    monkeypatch.setattr(qwen_mlx, "_diarization_env", lambda: None)
    qwen_mlx.QwenMlxEngine().transcribe_segments(
        tmp_path / "a.wav", language="zh", context=None,
        options=Options(diarize=True, min_speakers=min_speakers))
    cmd = fake.calls[0]
    got = cmd[cmd.index("--max-speakers") + 1] if "--max-speakers" in cmd else None
    assert got == expected_max


@pytest.mark.parametrize("code,name", [
    ("zh", "Chinese"), ("zh-Hant", "Chinese"), ("zh_CN", "Chinese"), ("zh-HK", "Chinese"),
    ("en", "English"), ("ja-jp", "ja-jp"), ("fr", "fr"),
])
def test_language_codes_sent_upstream(code, name):
    assert qwen_mlx.upstream_language(code) == name


def test_context_starting_with_a_dash_is_passed_safely(monkeypatch):
    fake = _FakeRun()
    monkeypatch.setattr(qwen_mlx.subprocess, "run", fake)
    qwen_mlx.QwenMlxEngine().transcribe(Path("a.wav"), language="en", context=["-O2", "gcc"])
    assert "--context=-O2 gcc" in fake.calls[0]


def test_engine_error_never_carries_a_token(monkeypatch):
    def failing(cmd, capture_output, text, env=None, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", "Illegal header value b'Bearer hf_SECRETSECRET'")
    monkeypatch.setattr(qwen_mlx.subprocess, "run", failing)
    with pytest.raises(RuntimeError) as e:
        qwen_mlx.QwenMlxEngine().transcribe(Path("a.wav"), language="en", context=None)
    assert "SECRET" not in str(e.value) and "hf_***" in str(e.value)


def test_tilde_in_pyannote_model_id_is_expanded(monkeypatch):
    monkeypatch.setenv("PYANNOTE_MODEL_ID", "~/models/pyannote")
    env = qwen_mlx._diarization_env()
    assert env["PYANNOTE_MODEL_ID"] == str(Path("~/models/pyannote").expanduser())


def test_home_relative_model_path_is_expanded():
    assert qwen_mlx.resolve_model("~/models/asr") == str(Path("~/models/asr").expanduser())


def test_engine_failure_raises_with_stderr_tail(monkeypatch):
    def failing(cmd, capture_output, text, env=None, **kw):
        return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="noise\nreal error here")
    monkeypatch.setattr(qwen_mlx.subprocess, "run", failing)
    with pytest.raises(RuntimeError, match="real error here"):
        qwen_mlx.QwenMlxEngine().transcribe(Path("a.wav"), language="en", context=None)


def _fake_cache(root: Path, repo: str) -> Path:
    base = root / ("models--" + repo.replace("/", "--"))
    snap = base / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.yaml").write_text("x", encoding="utf-8")
    (base / "refs").mkdir()
    (base / "refs" / "main").write_text("abc123", encoding="utf-8")
    return snap


def test_hf_cache_snapshot_and_token(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    snap = _fake_cache(tmp_path, "pyannote/speaker-diarization-community-1")
    assert hf_cache.snapshot("pyannote/speaker-diarization-community-1") == snap
    assert hf_cache.snapshot("nobody/missing") is None
    for var in hf_cache.TOKEN_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "no-token-file"))
    assert hf_cache.token() == ""
    monkeypatch.setenv("HF_TOKEN", "hf_abc")
    assert hf_cache.token() == "hf_abc"


def test_token_from_hf_login_file(monkeypatch, tmp_path):
    for var in hf_cache.TOKEN_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert hf_cache.token() == ""
    (tmp_path / "token").write_text("hf_fromlogin\n", encoding="utf-8")
    assert hf_cache.token() == "hf_fromlogin"


def test_token_source_names_where_it_came_from(monkeypatch, tmp_path):
    for var in hf_cache.TOKEN_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "token"))
    (tmp_path / "token").write_text("hf_login\n", encoding="utf-8")
    assert hf_cache.token_source() == ("hf_login", hf_cache.LOGIN)
    monkeypatch.setenv("PYANNOTE_AUTH_TOKEN", "hf_env")
    assert hf_cache.token_source() == ("hf_env", "PYANNOTE_AUTH_TOKEN")


def test_cache_dir_honours_the_legacy_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path))
    assert hf_cache.cache_dir() == tmp_path


def test_check_access_goes_through_hf_endpoint(monkeypatch):
    seen = {}

    def fake_open(req, timeout):
        seen["url"] = req.full_url
        raise urllib.error.HTTPError(req.full_url, 302, "Found", {}, None)
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example/")
    monkeypatch.setattr(hf_cache._OPENER, "open", fake_open)
    assert hf_cache.check_access("org/repo", "config.yaml", "hf_abc")[0] == "ok"
    assert seen["url"] == "https://hf-mirror.example/org/repo/resolve/main/config.yaml"


def test_malformed_token_is_rejected_without_echoing_it():
    status, detail = hf_cache.check_access("org/repo", "config.yaml", "hf_SECRET\nhf_two")
    assert status == "unauthorized" and "SECRET" not in detail


def test_cached_pipeline_is_used_without_a_token(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "no-token-file"))
    for var in (*hf_cache.TOKEN_VARS, "PYANNOTE_MODEL_ID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(qwen_mlx, "installed_version", lambda: (0, 4, 4))
    assert qwen_mlx._diarization_env() is None          # nothing cached yet
    snap = _fake_cache(tmp_path, qwen_mlx.PYANNOTE_PIPELINE)
    assert qwen_mlx._diarization_env()["PYANNOTE_MODEL_ID"] == str(snap)
    monkeypatch.setenv("HF_TOKEN", "hf_abc")            # a token means: let upstream download
    assert qwen_mlx._diarization_env() is None
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr(qwen_mlx, "installed_version", lambda: (0, 3, 2))
    assert qwen_mlx._diarization_env() is None          # pyannote 3.1 era: leave it alone
