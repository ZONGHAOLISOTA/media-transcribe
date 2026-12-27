"""Engine package: registers built-ins and discovers third-party engines.

Importing this package (which happens on the first ``media_transcribe.engines``
reference) populates the registry, because Python does not auto-import new
engine modules.
"""

from __future__ import annotations

from ..redact import redact
from .base import (
    Engine, available_engines, default_engine, get_engine, record_plugin_problem, register,
)

__all__ = ["Engine", "register", "get_engine", "available_engines", "default_engine"]


def _load_builtins() -> None:
    # Importing the module runs its module-level ``register(...)`` call.
    from . import qwen_cuda, qwen_mlx  # noqa: F401


def _load_entry_points() -> None:
    """Discover third-party engines declared under ``media_transcribe.engines``.

    A package cannot replace a built-in engine: one left over from before that
    engine was built in would otherwise shadow it without a word.
    """
    from importlib.metadata import entry_points

    try:
        group = entry_points(group="media_transcribe.engines")
    except TypeError:  # pragma: no cover - very old importlib.metadata
        group = entry_points().get("media_transcribe.engines", [])  # type: ignore[attr-defined]

    for ep in group:
        package = getattr(getattr(ep, "dist", None), "name", None) or "another package"
        taken = (f"is built in; the one from {package} is ignored — uninstall that package")
        if ep.name in _BUILTINS:
            record_plugin_problem(ep.name, taken)
            continue
        try:
            obj = ep.load()
            engine = obj() if isinstance(obj, type) else obj
            if engine.name in _BUILTINS:
                record_plugin_problem(engine.name, taken)
            else:
                register(engine)
        except Exception as e:  # noqa: BLE001 - a broken plugin must not crash the tool
            record_plugin_problem(ep.name, redact(f"could not be loaded: {type(e).__name__}: {e}"))


_load_builtins()
_BUILTINS = frozenset(available_engines())
_load_entry_points()
