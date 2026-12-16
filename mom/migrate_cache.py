# SPDX-License-Identifier: Apache-2.0
"""One-way converter from the old pickle caches to the versioned
formats (`python -m mom` no longer reads pickles at all):

  python -m mom.migrate_cache geoms.pkl [more.pkl ...] [--out DIR]

  BoardGeometry / {name: BoardGeometry}  ->  <stem>.ffgeo.json.gz
  bridged MomBoardModel (.bridge_cache)  ->  <stem>.npz

Geometry caches are what `python -m mom <cache>` takes as input.
Converted bridge models are for the drivers that take a model path
explicitly (validation/p40_*); the CLI's own bridge cache is keyed
differently now (canonical JSON, not pickle bytes), so it simply
re-bridges once and re-caches - old files are never hit again.

Unpickling runs through an allowlist (FieldForge model classes and
numpy array reconstruction only), so a hostile or foreign pickle is
refused rather than executed. Still: only convert files you made."""
from __future__ import annotations

import argparse
import io
import pickle
import sys
from pathlib import Path

_ALLOWED_PREFIXES = ("pyff.model", "mom.board", "mom.rooftop",
                     "mom.shielded")
_ALLOWED_NAMES = {
    ("builtins", "complex"), ("builtins", "set"),
    ("builtins", "frozenset"), ("builtins", "slice"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy", "bool_"), ("numpy", "float64"), ("numpy", "int64"),
    ("numpy", "complex128"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
}


class _Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED_NAMES or any(
                module == p or module.startswith(p + ".")
                for p in _ALLOWED_PREFIXES):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"refusing to load {module}.{name}: not a FieldForge "
            "cache class")


def _load_pickle(path):
    return _Restricted(io.BytesIO(Path(path).read_bytes())).load()


def migrate(path, out_dir=None):
    """Convert one pickle; returns the written Path."""
    from pyff.geomcache import save_geometry_cache
    from pyff.model import BoardGeometry

    from .board import MomBoardModel
    from .modelio import save_model
    path = Path(path)
    out_dir = Path(out_dir) if out_dir else path.parent
    obj = _load_pickle(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, MomBoardModel):
        return save_model(out_dir / f"{path.stem}.npz", obj)
    if isinstance(obj, BoardGeometry):
        obj = {path.stem: obj}
    if isinstance(obj, dict) and obj and all(
            isinstance(k, str) and isinstance(v, BoardGeometry)
            for k, v in obj.items()):
        return save_geometry_cache(
            out_dir / f"{path.stem}.ffgeo.json.gz", obj)
    raise ValueError(
        f"{path}: holds {type(obj).__name__}, not a BoardGeometry "
        "cache or a bridged MoM model")


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m mom.migrate_cache",
        description="Convert old FieldForge pickle caches to the "
                    "versioned JSON / npz formats (one way).")
    ap.add_argument("pickles", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: next to each "
                         "input)")
    args = ap.parse_args(argv)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    rc = 0
    for p in args.pickles:
        try:
            w = migrate(p, args.out)
            print(f"{p} -> {w}")
        except Exception as e:
            print(f"{p}: FAILED ({e})", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
