"""``python -m ops``: the study's configuration and the state of a run.

    python -m ops show|validate|get <a.b.c>|plan [--workers N]|snapshot <dir>|verify <run dir>|status|progress

Everything is read from ``config/paper3.toml`` (or ``--config FILE`` / ``$SAR_CONFIG``), with ``--set a.b=value`` overrides.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from settings import loader
from settings.schema import Config, ConfigError


def get_path(cfg: Config, dotted: str) -> Any:
    node: Any = cfg.to_dict()
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            raise ConfigError(f"{dotted}: no such key")
        node = node[k]
    return node


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["progress"]:                    # where is the training? reads logs only
        from ops.progress import main as progress_main

        return progress_main(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m ops", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show")
    sub.add_parser("validate")
    pl = sub.add_parser("plan")
    pl.add_argument("--workers", type=int, default=None, help="assume this many workers instead of asking the cluster")
    g = sub.add_parser("get")
    g.add_argument("key")
    sub.add_parser("status")
    sn = sub.add_parser("snapshot")
    sn.add_argument("dest", type=Path)
    vf = sub.add_parser("verify", help="re-check a run's provenance.json: its artifacts, its source snapshot and the working tree")
    vf.add_argument("run_dir", type=Path)
    a = ap.parse_args(argv)
    try:
        cfg = loader.load(a.config, a.sets)
    except ConfigError as exc:
        print(f"[config] INVALID: {exc}", file=sys.stderr)
        return 2
    if a.cmd == "show":
        print(loader.effective_json(cfg))
    elif a.cmd == "validate":
        src = loader.resolve_path(a.config)
        print(f"[config] OK ({src or 'built-in defaults'}{' + ' + str(len(a.sets)) + ' override(s)' if a.sets else ''})")
    elif a.cmd == "plan":
        from ops.plan import make_plan, render

        print(render(make_plan(cfg, workers=a.workers)))
    elif a.cmd == "get":
        v = get_path(cfg, a.key)
        print(json.dumps(list(v) if isinstance(v, tuple) else v) if isinstance(v, (dict, list, tuple)) else v)
    elif a.cmd == "status":
        from ops.status import status

        print(status(cfg.run.timesteps))
    elif a.cmd == "verify":
        from settings.provenance import verify_manifest

        manifest = a.run_dir / "provenance.json"
        if not manifest.is_file():
            print(f"[verify] {manifest} not found", file=sys.stderr)
            return 2
        results = verify_manifest(manifest)
        for status_, message in results:
            print(f"[verify] {status_:4s} {message}")
        return 1 if any(s_ == "FAIL" for s_, _ in results) else 0
    elif a.cmd == "snapshot":
        a.dest.mkdir(parents=True, exist_ok=True)
        src = loader.resolve_path(a.config)
        if src is not None:
            shutil.copy2(src, a.dest / "run_config.toml")
            for parent in loader.chain(src)[1:]:             # a config that extends another is not the whole recipe without it
                shutil.copy2(parent, a.dest / f"run_config.extends.{parent.name}")
        (a.dest / "run_config_effective.json").write_text(loader.effective_json(cfg))
        print(f"[config] recorded in {a.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
