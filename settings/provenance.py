"""Provenance: exactly what code and data a run used, written next to its results, and a way to check it afterwards. Standard library only.

A run directory that holds ``manifest.json`` (and ``source_snapshot.tar.gz``) can be audited without the machine that made it:

  * ``source_sha256`` / ``source_files``: a hash over every source file (path + content) of the working tree at the start of the run, dirty or not.
    The snapshot is the same files in a deterministic tar.gz, so the exact code can be unpacked and re-run even though it was never committed.
  * ``artifacts``: sha256 and size of every input and output that matters (checkpoint, effective config, detector card, link trace bank, ns-3 binary
    and fading trace, ...), keyed by a role name.
  * ``environment``: interpreter, library versions, host, CPU count, command line, wall-clock times, seeds.
  * ``verify_manifest``: recomputes all of it and reports what no longer matches.

The tree is dirty by design in this project (nothing is committed unless the owner asks); the snapshot is what makes that auditable.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import platform
import socket
import subprocess
import sys
import tarfile
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
SOURCE_SUFFIXES = (".py", ".toml", ".cc", ".sh")
# never part of "the code": outputs, data, the interpreter's own tree, bundles (a bundle is an artifact, hashed on its own), the thesis, caches
EXCLUDE_PREFIXES = ("logs/", "data/", ".venv/", ".git/", "deploy/bundles/", "Thesis/", "Conf_Papers/", "ns3/build/", "ns3/bin/", "ns3/fading/",
                    "dataset/", "markers/", "__pycache__/", ".pytest_cache/")
PACKAGES = ("torch", "numpy", "scipy", "ray", "gymnasium", "onnxruntime", "ultralytics", "opencv-python", "mavsdk")


def file_sha256(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _git(root: Path, *args: str) -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def git_state(root: Path = REPO) -> Dict[str, Any]:
    sha = (_git(root, "rev-parse", "HEAD") or "").strip() or "unknown"
    status = _git(root, "status", "--porcelain")
    branch = (_git(root, "rev-parse", "--abbrev-ref", "HEAD") or "").strip() or "unknown"
    return {"sha": sha, "branch": branch, "dirty": bool(status.strip()) if status is not None else None,
            "changed_paths": len(status.splitlines()) if status else 0}


def source_files(root: Path = REPO) -> List[str]:
    """Repo-relative paths of the source files that exist now: tracked and untracked-not-ignored (git), else a directory walk."""
    listed = _git(root, "ls-files", "-co", "--exclude-standard")
    if listed:
        names = [n for n in listed.splitlines() if n]
    else:
        names = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]
    keep = [n for n in names if n.endswith(SOURCE_SUFFIXES) and not n.startswith(EXCLUDE_PREFIXES) and (root / n).is_file()]
    return sorted(set(keep))


def source_manifest(root: Path = REPO) -> Dict[str, str]:
    return {n: file_sha256(root / n) for n in source_files(root)}


def combined_sha256(files: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for n in sorted(files):
        h.update(f"{n}\0{files[n]}\n".encode())
    return h.hexdigest()


def write_snapshot(out: Path, root: Path = REPO, files: Optional[Iterable[str]] = None) -> str:
    """A deterministic tar.gz of the source files (sorted, mtime 0, uid 0). Returns the sha256 of the archive."""
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for n in sorted(files if files is not None else source_files(root)):
                data = (root / n).read_bytes()
                ti = tarfile.TarInfo(n)
                ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = len(data), 0, 0o644, 0, 0, "", ""
                tar.addfile(ti, io.BytesIO(data))
    out.write_bytes(buf.getvalue())
    return hashlib.sha256(buf.getvalue()).hexdigest()


def environment() -> Dict[str, Any]:
    pk = {}
    for name in PACKAGES:
        try:
            pk[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {"python": sys.version.split()[0], "platform": platform.platform(), "host": socket.gethostname(), "cpu_count": os.cpu_count(),
            "packages": pk, "argv": list(sys.argv), "cwd": os.getcwd(),
            "env": {k: os.environ.get(k, "") for k in ("OMP_NUM_THREADS", "MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "SAR_CONFIG", "PYTHONHASHSEED")}}


def artifact(path: Path | str) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"path": str(path), "missing": True}
    return {"path": str(path), "sha256": file_sha256(p), "bytes": p.stat().st_size}


def collect(role: str, artifacts: Optional[Mapping[str, Path | str]] = None, extra: Optional[Mapping[str, Any]] = None, root: Path = REPO,
            snapshot_to: Optional[Path] = None) -> Dict[str, Any]:
    """The manifest dict. ``snapshot_to``: also write the source snapshot there and record its hash."""
    files = source_manifest(root)
    m: Dict[str, Any] = {"manifest_version": 1, "role": role, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "git": git_state(root), "source_sha256": combined_sha256(files), "n_source_files": len(files),
                         "source_files": files, "environment": environment(),
                         "artifacts": {k: artifact(v) for k, v in (artifacts or {}).items()}, "extra": dict(extra or {})}
    if snapshot_to is not None:
        m["source_snapshot"] = {"path": snapshot_to.name, "sha256": write_snapshot(snapshot_to, root, files)}
    return m


def write_manifest(directory: Path, role: str, artifacts: Optional[Mapping[str, Path | str]] = None, extra: Optional[Mapping[str, Any]] = None,
                   root: Path = REPO, snapshot: bool = True, name: str = "manifest.json") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    m = collect(role, artifacts, extra, root, directory / "source_snapshot.tar.gz" if snapshot else None)
    out = directory / name
    out.write_text(json.dumps(m, indent=1, sort_keys=True, default=str))
    return out


def update_manifest(path: Path, artifacts: Optional[Mapping[str, Path | str]] = None, extra: Optional[Mapping[str, Any]] = None) -> None:
    """Add artifacts (e.g. outputs that exist only at the end of a run) and extra fields to a manifest written earlier."""
    m = json.loads(path.read_text())
    m.setdefault("artifacts", {}).update({k: artifact(v) for k, v in (artifacts or {}).items()})
    m.setdefault("extra", {}).update(dict(extra or {}))
    m["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path.write_text(json.dumps(m, indent=1, sort_keys=True, default=str))


def verify_manifest(path: Path, root: Path = REPO, base: Optional[Path] = None) -> List[Tuple[str, str]]:
    """[(status, message)] with status OK / WARN / FAIL. Artifact paths are tried as given, then relative to ``base`` (default: the manifest's folder).
    FAIL: an artifact or the snapshot is missing or changed. WARN: the working tree differs from the run's source (expected after later work)."""
    out: List[Tuple[str, str]] = []
    m = json.loads(path.read_text())
    base = base or path.parent
    for role, a in sorted((m.get("artifacts") or {}).items()):
        cand = [Path(a["path"]), base / a["path"], base / Path(a["path"]).name, root / a["path"]]
        p = next((c for c in cand if c.is_file()), None)
        if a.get("missing"):
            out.append(("WARN", f"artifact {role}: was already missing when the manifest was written"))
        elif p is None:
            out.append(("FAIL", f"artifact {role}: {a['path']} not found"))
        elif file_sha256(p) != a["sha256"]:
            out.append(("FAIL", f"artifact {role}: {p} changed (sha256 differs from the manifest)"))
        else:
            out.append(("OK", f"artifact {role}: {a['sha256'][:12]}"))
    snap = m.get("source_snapshot")
    if snap:
        sp = base / snap["path"]
        if not sp.is_file():
            out.append(("FAIL", f"source snapshot {snap['path']} missing"))
        elif file_sha256(sp) != snap["sha256"]:
            out.append(("FAIL", "source snapshot changed (sha256 differs)"))
        else:
            with tarfile.open(sp, "r:gz") as tar:
                got = {ti.name: hashlib.sha256(tar.extractfile(ti).read()).hexdigest() for ti in tar.getmembers()}
            ok = combined_sha256(got) == m["source_sha256"] and got == m["source_files"]
            out.append(("OK" if ok else "FAIL", f"source snapshot holds {len(got)} files, "
                                                f"{'matching' if ok else 'NOT matching'} the manifest's source hash {m['source_sha256'][:12]}"))
    now = source_manifest(root)
    if combined_sha256(now) == m["source_sha256"]:
        out.append(("OK", "the working tree is exactly the code this run used"))
    else:
        old = m["source_files"]
        changed = sorted(n for n in set(old) | set(now) if old.get(n) != now.get(n))
        out.append(("WARN", f"the working tree has changed since this run: {len(changed)} file(s), e.g. {', '.join(changed[:4])}"
                            " (the snapshot is the code that ran)"))
    return out
