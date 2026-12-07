"""Auto-discover dataset adapters and load them on demand.

A dataset is "registered" simply by living at
`experiments/datasets/<name>/adapter.py` and exporting `load() -> RDDSample`.
There is no central list to keep in sync.

An adapter that does not produce an RDDSample (the dose-schedule adapters, whose
unit carries a dose A rather than a binary treatment, and whose `load()` returns a
DataFrame or is absent) opts out with a top-level line

    IN_REGISTRY = False

It is then left out of `list_datasets()`, `iter_available()` and the runner, and
its callers import the adapter module directly.
"""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Iterator, List, Tuple

from experiments._core.sample import RDDSample

_DATASETS_DIR = Path(__file__).parent.parent / "datasets"
_DATASETS_PKG = "experiments.datasets"
_OPT_OUT = "IN_REGISTRY"


def _opted_out(adapter: Path) -> bool:
    """True if adapter.py assigns ``IN_REGISTRY = False`` at top level.

    Read from the source, not by import, so that listing datasets never runs
    adapter code (or fails on an adapter's optional dependency)."""
    tree = ast.parse(adapter.read_text(encoding="utf-8"), filename=str(adapter))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == _OPT_OUT for t in targets):
            return isinstance(value, ast.Constant) and value.value is False
    return False


def list_datasets() -> List[str]:
    """All dataset names with an adapter.py file present that has not opted
    out with ``IN_REGISTRY = False``, sorted."""
    if not _DATASETS_DIR.exists():
        return []
    return sorted(
        p.name
        for p in _DATASETS_DIR.iterdir()
        if p.is_dir()
        and not p.name.startswith("_")
        and (p / "adapter.py").exists()
        and not _opted_out(p / "adapter.py")
    )


def load(name: str) -> RDDSample:
    """Load a single dataset by name. Raises whatever the adapter raises
    (FileNotFoundError for missing data, etc.)."""
    module = importlib.import_module(f"{_DATASETS_PKG}.{name}.adapter")
    if getattr(module, _OPT_OUT, True) is False:
        raise ValueError(
            f"{name} is not in the registry ({_OPT_OUT} = False in its adapter.py); "
            f"import {_DATASETS_PKG}.{name}.adapter directly"
        )
    hint = (
        f"; if {name} is not an RDD sample (e.g. a dose-schedule adapter), "
        f"set {_OPT_OUT} = False in its adapter.py"
    )
    if not hasattr(module, "load"):
        raise TypeError(f"{name}.adapter has no load(){hint}")
    sample = module.load()
    if not isinstance(sample, RDDSample):
        raise TypeError(
            f"{name}.adapter.load() returned {type(sample).__name__}, "
            f"expected RDDSample{hint}"
        )
    return sample


def iter_available() -> Iterator[Tuple[str, RDDSample]]:
    """Yield (name, sample) for every dataset whose data is present.

    Skips datasets that raise FileNotFoundError (data not yet downloaded);
    re-raises any other exception so adapter bugs are visible.
    """
    for name in list_datasets():
        try:
            yield name, load(name)
        except FileNotFoundError as e:
            print(f"[skip] {name}: {e}")
