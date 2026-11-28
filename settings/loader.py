"""Load ``config/paper3.toml`` (data only; this package is the code that reads it) into a validated :class:`~settings.schema.Config`.

Precedence, lowest to highest:  built-in defaults  <  the TOML file  <  ``$SAR_CONFIG_SET`` / ``--set a.b=c``.
The file is ``$SAR_CONFIG`` when set, else ``config/paper3.toml`` at the repo root; a missing default file means
"all defaults" (which are paper 2's recipe).

Pure standard library (``tomllib``): it runs on every Ray worker without installing anything.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import os
import tomllib
import typing
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from settings.schema import ConfigError, Config, StageOverride

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "paper3.toml"


def _close(name: str, known: Iterable[str]) -> str:
    m = difflib.get_close_matches(name, list(known), n=1)
    return f" (did you mean '{m[0]}'?)" if m else ""


def _join(path: str, key: Any) -> str:
    return f"{path}.{key}" if path else str(key)


def _coerce(tp: Any, v: Any, path: str) -> Any:
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        return _build(tp, v, path)
    if origin is typing.Union:                                   # Optional[X]
        inner = [a for a in typing.get_args(tp) if a is not type(None)][0]
        return _coerce(inner, v, path)
    if origin is tuple:
        if not isinstance(v, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {type(v).__name__}")
        item = typing.get_args(tp)[0]
        return tuple(_coerce(item, x, f"{path}[{i}]") for i, x in enumerate(v))
    if origin is dict:
        if not isinstance(v, dict):
            raise ConfigError(f"{path}: expected a table, got {type(v).__name__}")
        vt = typing.get_args(tp)[1]
        return {str(k): _coerce(vt, x, _join(path, k)) for k, x in v.items()}
    if tp is bool:
        if not isinstance(v, bool):
            raise ConfigError(f"{path}: expected true/false, got {v!r}")
        return v
    if tp is int:
        if isinstance(v, bool) or not isinstance(v, int):
            if isinstance(v, float) and v.is_integer():
                return int(v)
            raise ConfigError(f"{path}: expected an integer, got {v!r}")
        return v
    if tp is float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ConfigError(f"{path}: expected a number, got {v!r}")
        return float(v)
    if tp is str:
        if not isinstance(v, str):
            raise ConfigError(f"{path}: expected a string, got {v!r}")
        return v
    return v


def _build(cls: Any, data: Any, path: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a table, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    known = [f.name for f in dataclasses.fields(cls)]
    for k in data:
        if k not in known:
            raise ConfigError(f"{_join(path, k)}: unknown key{_close(k, known)}")
    return cls(**{f.name: _coerce(hints[f.name], data[f.name], _join(path, f.name)) for f in dataclasses.fields(cls) if f.name in data})


def parse_set(text: str) -> tuple:
    """``'ppo.learning_rate=2e-4'`` -> (['ppo', 'learning_rate'], 0.0002). Values use TOML syntax (numbers, true,
    "strings", [lists]); anything that does not parse is taken as a bare string."""
    if "=" not in text:
        raise ConfigError(f"--set {text!r}: expected key.path=value")
    key, _, raw = text.partition("=")
    keys = [k.strip() for k in key.strip().split(".") if k.strip()]
    if not keys:
        raise ConfigError(f"--set {text!r}: empty key")
    try:
        val = tomllib.loads(f"v = {raw.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        val = raw.strip()
    return keys, val


def apply_sets(data: Dict[str, Any], sets: Sequence[str]) -> Dict[str, Any]:
    for s in sets:
        keys, val = parse_set(s)
        node = data
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ConfigError(f"--set {s!r}: '{k}' is not a table")
        node[keys[-1]] = val
    return data


def env_sets() -> List[str]:
    raw = os.environ.get("SAR_CONFIG_SET", "")
    return [x.strip() for x in raw.replace("\n", ";").split(";") if x.strip()]


def resolve_path(path: Optional[os.PathLike] = None) -> Optional[Path]:
    p = path or os.environ.get("SAR_CONFIG")
    if p:
        p = Path(p)
        if not p.is_file():
            raise ConfigError(f"config file {p} does not exist")
        return p
    return DEFAULT_PATH if DEFAULT_PATH.is_file() else None


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    """Tables merge key by key; anything else (numbers, strings, lists) is replaced by the child's value."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def chain(path: Path, _seen: Optional[tuple] = None) -> List[Path]:
    """The file and the files it ``extends`` (top-level ``extends = "paper3.toml"``, relative to the file), the file first. A config that is a few lines of difference from
    another says so instead of copying it, so the two can never drift apart."""
    seen = (_seen or ()) + (path.resolve(),)
    try:
        head = tomllib.loads(path.read_text()).get("extends")
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: not valid TOML: {exc}") from exc
    if head is None:
        return [path]
    if not isinstance(head, str):
        raise ConfigError(f"{path}: extends must be a file name")
    parent = (path.parent / head)
    if not parent.is_file():
        raise ConfigError(f"{path}: extends {head!r}, which does not exist")
    if parent.resolve() in seen:
        raise ConfigError(f"{path}: extends itself through {head!r}")
    return [path] + chain(parent, seen)


def read_file(path: Path) -> Dict[str, Any]:
    """The file's tables with everything it extends underneath (the child wins)."""
    data: Dict[str, Any] = {}
    for p in reversed(chain(path)):
        try:
            data = _merge(data, tomllib.loads(p.read_text()))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{p}: not valid TOML: {exc}") from exc
    data.pop("extends", None)
    return data


def load(path: Optional[os.PathLike] = None, sets: Sequence[str] = ()) -> Config:
    """The validated configuration. ``sets`` are applied after the file and after ``$SAR_CONFIG_SET``."""
    p = resolve_path(path)
    data: Dict[str, Any] = read_file(p) if p is not None else {}
    apply_sets(data, list(env_sets()) + list(sets))
    return _build(Config, data, "").validate() if data else Config().validate()


_CACHE: Dict[str, Config] = {}


def central() -> Config:
    """The process-wide configuration (parsed once). Used at import time by ppo/config.py and ppo/curriculum.py."""
    key = f"{os.environ.get('SAR_CONFIG', '')}|{os.environ.get('SAR_CONFIG_SET', '')}"
    if key not in _CACHE:
        _CACHE[key] = load()
    return _CACHE[key]


def reset_cache() -> None:
    _CACHE.clear()


def effective_json(cfg: Config) -> str:
    return json.dumps(cfg.to_dict(), indent=2, sort_keys=True, default=str)
