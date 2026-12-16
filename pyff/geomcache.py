# SPDX-License-Identifier: Apache-2.0
"""Versioned on-disk cache of extracted BoardGeometry objects.

Replaces the pickle caches the MoM product loop used to read: a pickle
executes arbitrary code on load and silently breaks whenever a model
class moves, so it is not a format to accept from users. This one is
plain JSON (optionally gzip'd when the filename ends in ``.gz``):

    {"format": "fieldforge-geometry-cache",
     "cache_version": 1,
     "geometries": {"<name>": <BoardGeometry.to_dict()>, ...}}

Each entry carries BoardGeometry's own ``schema_version``, so the model
schema and the container evolve independently. A bare BoardGeometry
JSON (``BoardGeometry.to_json``) is accepted as a one-entry cache.

Suggested extension: ``.ffgeo.json`` (or ``.ffgeo.json.gz``). Old
``.pkl`` caches convert one way with ``python -m mom.migrate_cache``.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

from .model import BoardGeometry

FORMAT = "fieldforge-geometry-cache"
CACHE_VERSION = 1
SUFFIXES = (".json", ".json.gz")


class GeometryCacheError(ValueError):
    pass


def is_cache_path(path) -> bool:
    return str(path).lower().endswith(SUFFIXES)


def _open(path: Path, mode: str):
    if str(path).lower().endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def cache_stem(path) -> str:
    """Filename without the cache suffixes ('a.ffgeo.json.gz' -> 'a')."""
    name = Path(path).name
    for suf in (".gz", ".json", ".ffgeo"):
        if name.lower().endswith(suf):
            name = name[:-len(suf)]
    return name


def save_geometry_cache(path, geometries) -> Path:
    """Write {name: BoardGeometry}. A single BoardGeometry is stored
    under the file's stem."""
    path = Path(path)
    if isinstance(geometries, BoardGeometry):
        geometries = {cache_stem(path): geometries}
    doc = {"format": FORMAT, "cache_version": CACHE_VERSION,
           "geometries": {}}
    for name, g in geometries.items():
        if not isinstance(name, str):
            raise GeometryCacheError(
                f"cache entry names must be str, got {name!r}")
        if not isinstance(g, BoardGeometry):
            raise GeometryCacheError(
                f"entry {name!r} is {type(g).__name__}, "
                "not a BoardGeometry")
        doc["geometries"][name] = g.to_dict()
    with _open(path, "w") as fh:
        # no sort_keys: entry order is part of the cache (gauntlet
        # drivers iterate it), and to_dict() is already deterministic
        json.dump(doc, fh, separators=(",", ":"))
        fh.write("\n")
    return path


def load_geometry_cache(path) -> dict:
    """Read a cache -> {name: BoardGeometry} (insertion-ordered)."""
    path = Path(path)
    if path.suffix.lower() in (".pkl", ".pickle"):
        raise GeometryCacheError(
            f"{path}: pickle caches are no longer read (a pickle runs "
            "code on load). Convert once with\n"
            f"  python -m mom.migrate_cache {path}\n"
            "and pass the .ffgeo.json.gz it writes.")
    try:
        with _open(path, "r") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as e:
        raise GeometryCacheError(f"{path}: not readable JSON ({e})")
    if not isinstance(doc, dict):
        raise GeometryCacheError(f"{path}: top level is not an object")
    if doc.get("format") != FORMAT:
        if "schema_version" in doc and "copper" in doc:
            # bare BoardGeometry.to_json() file
            return {cache_stem(path): BoardGeometry.from_dict(doc)}
        raise GeometryCacheError(
            f"{path}: not a {FORMAT} file "
            f"(format={doc.get('format')!r})")
    version = doc.get("cache_version")
    if version != CACHE_VERSION:
        raise GeometryCacheError(
            f"{path}: cache_version {version!r} not supported "
            f"(this reader: {CACHE_VERSION})")
    return {name: BoardGeometry.from_dict(d)
            for name, d in doc["geometries"].items()}


def env_cache_path(default=None):
    """Geometry-cache path for the validation drivers: $FF_GEOMS, or
    the pre-migration name $FF_GEOMS_PKL (its VALUE must now point at
    a .ffgeo.json[.gz] file - load_geometry_cache rejects pickles)."""
    import os
    p = os.environ.get("FF_GEOMS") or os.environ.get("FF_GEOMS_PKL")
    if p:
        return Path(p)
    return Path(default) if default is not None else None
