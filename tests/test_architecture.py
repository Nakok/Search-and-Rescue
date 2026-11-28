"""Module boundaries, enforced. Imports are read from the source (AST), so a lazy import inside a function counts too.
The layers, bottom to top:
    settings, ops      stdlib only. They must work when everything else is broken (they are what you run to find out why).
    ppo.config         the experiment constants (world, tiers, protocol arms). Reads only `settings`, so every layer may use it.
    env                the training world and its link (ns-3 bank, Godot client). Never the trainer, the study or the tooling.
    simulation         the ns-3 and Godot programs' Python side (bank builder). May use env; never the trainer.
    ppo                training and the study.
A failure names the file, the import, and the rule.
"""
import ast
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PACKAGES = ("settings", "ops", "env", "ppo", "simulation")
STDLIB = set(sys.stdlib_module_names)


def _py_files(top: str):
    base = REPO / top
    return [p for p in base.rglob("*.py") if "__pycache__" not in p.parts and "dataset" not in p.relative_to(REPO).parts[:2]
            or p.name in ("build_markers.py", "field_data.py", "print_markers.py")]


def imports_of(path: Path):
    """Every absolute import in the file as (module, line)."""
    tree = ast.parse(path.read_text())
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out += [(a.name, n.lineno) for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.append((n.module, n.lineno))
            out += [(f"{n.module}.{a.name}", n.lineno) for a in n.names if (REPO / Path(*n.module.split(".")) / f"{a.name}.py").exists()]
    return out


def local_imports(path: Path):
    return [(m, ln) for m, ln in imports_of(path) if m.split(".")[0] in PACKAGES]


def under(path: Path, prefix: str) -> bool:
    rel = path.relative_to(REPO).with_suffix("")
    return ".".join(rel.parts).startswith(prefix)


def violations(source_prefix: str, forbidden, allowed_files=()):
    bad = []
    for top in PACKAGES:
        for p in _py_files(top):
            if not under(p, source_prefix):
                continue
            rel = str(p.relative_to(REPO))
            for mod, ln in local_imports(p):
                if any(mod == f or mod.startswith(f + ".") for f in forbidden) and (rel, mod) not in allowed_files:
                    bad.append(f"{rel}:{ln} imports {mod}")
    return bad


# ── whole-package rules ──────────────────────────────────────────────────

@pytest.mark.parametrize("package,allowed_local", [
    ("settings", ("settings",)),
    ("ops", ("settings", "ops")),
])
def test_the_tooling_packages_use_only_the_standard_library(package, allowed_local):
    bad = []
    for p in _py_files(package):
        for mod, ln in imports_of(p):
            top = mod.split(".")[0]
            if top not in STDLIB and top not in allowed_local:
                bad.append(f"{p.relative_to(REPO)}:{ln} imports {mod}")
    assert not bad, "\n".join(bad)


def test_config_holds_only_configuration_files():
    names = sorted(p.name for p in (REPO / "config").iterdir())
    assert names and all(n.endswith(".toml") for n in names), f"config/ must hold only .toml files, found {names}"


def test_ppo_config_reads_only_the_settings_package():
    bad = [f"ppo/config.py:{ln} imports {m}" for m, ln in local_imports(REPO / "ppo" / "config.py") if not m.startswith("settings")]
    assert not bad, "the experiment definitions must stay importable by env/ without a cycle:\n" + "\n".join(bad)


# ── layer rules ──────────────────────────────────────────────────────────

def test_the_world_does_not_reach_up_into_training_or_the_tooling():
    bad = [v for v in violations("env", ("ppo", "ops", "simulation")) if " imports ppo.config" not in v]
    bad += [v for v in violations("simulation", ("ppo", "ops")) if " imports ppo.config" not in v]
    bad += violations("ppo", ("ops",))
    assert not bad, "\n".join(bad)


def test_only_the_tooling_imports_the_tooling():
    bad = [v for top in PACKAGES if top != "ops" for v in violations(top, ("ops",))]
    assert not bad, "\n".join(bad)


def test_production_code_never_imports_tests():
    bad = []
    for top in PACKAGES:
        for p in _py_files(top):
            bad += [f"{p.relative_to(REPO)}:{ln} imports {m}" for m, ln in imports_of(p) if m.split(".")[0] == "tests"]
    assert not bad, "\n".join(bad)


# ── no import cycles between packages ──

def _imported_modules() -> set:
    return {m for top in PACKAGES for p in _py_files(top) for m, _ in local_imports(p)}


def _is_program(mod: str, imported: set) -> bool:
    """A script nobody imports (it has a __main__ guard): what it imports cannot be part of a cycle through it."""
    path = REPO / Path(*mod.split("."))
    path = path.with_suffix(".py") if path.with_suffix(".py").exists() else path / "__init__.py"
    return path.exists() and mod not in imported and "__main__" in path.read_text()


def _unit(mod: str, imported: set = frozenset()) -> str:
    parts = mod.split(".")
    if mod == "ppo.config" or mod.startswith("ppo.config."):
        return "ppo.config"                      # the constants leaf: reads only `settings`, so env may use it without a cycle
    if parts[0] in ("ppo", "env", "simulation") and _is_program(mod, imported):
        return mod
    return parts[0]


def test_there_are_no_import_cycles_between_packages():
    edges, imported = {}, _imported_modules()
    for top in PACKAGES:
        for p in _py_files(top):
            u = _unit(".".join(p.relative_to(REPO).with_suffix("").parts), imported)
            for mod, _ in local_imports(p):
                v = _unit(mod, imported)
                if v != u:
                    edges.setdefault(u, set()).add(v)
    tolerated: set = set()
    def reaches(a, b, seen=()):
        return any(n == b or (n not in seen and reaches(n, b, seen + (a,))) for n in edges.get(a, ()))

    cycles = sorted({tuple(sorted((a, b))) for a in edges for b in edges.get(a, ()) if reaches(b, a) and (a, b) not in tolerated})
    assert not cycles, f"import cycles between packages: {cycles}"


# ── every test file is filed under an area (tests/conftest.py), so `./check.sh <area>` cannot silently miss one ──

def test_every_test_file_belongs_to_an_area():
    from tests import conftest
    files = {p.stem for p in (REPO / "tests").glob("test_*.py")}
    orphans = sorted(files - set(conftest.AREA_OF))
    stale = sorted(set(conftest.AREA_OF) - files)
    assert not orphans, f"add these to AREAS in tests/conftest.py: {orphans}"
    assert not stale, f"AREAS lists test files that no longer exist: {stale}"
