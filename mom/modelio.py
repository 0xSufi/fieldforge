# SPDX-License-Identifier: Apache-2.0
"""Versioned on-disk form of a bridged MoM model (the bridge cache).

Polygon rasterization dominates big boards (jetson_can: ~1 h CPU vs a
212 s solve), so `python -m mom` caches the bridged MomBoardModel. The
cache used to be a pickle; this is a `.npz` loaded with
``allow_pickle=False`` - nothing in it can execute on load, and a
format bump is detected instead of mis-read:

    header   JSON string: format, version, grid, stack, ports, meta
    mask_<i> bool (nx, ny) metal mask of level i

Everything else on the model (DOF tables, wall half-weights, offsets)
is derived in MultiRooftopZ.__init__, so a loaded model is rebuilt
through the same constructor the bridge uses - bit-identical DOFs.

JSON has no tuple or complex; both are tagged so the round trip is
exact (meta["iports"] entries are tuples that downstream code indexes
and compares)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = "fieldforge-mom-model"
# 2 (2026-12-23): the grid pitch comes from the drawn width - same
# bridge_kw, a different model, so a version 1 file must miss
MODEL_VERSION = 2


class ModelCacheError(ValueError):
    pass


def _enc(o):
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.complexfloating, complex)):
        c = complex(o)
        return {"__complex__": [c.real, c.imag]}
    if o is None or isinstance(o, str):
        return o
    if isinstance(o, tuple):
        return {"__tuple__": [_enc(v) for v in o]}
    if isinstance(o, list):
        return [_enc(v) for v in o]
    if isinstance(o, dict):
        for k in o:
            if not isinstance(k, str):
                raise ModelCacheError(
                    f"non-str dict key {k!r} is not serializable")
            if k in ("__tuple__", "__complex__"):
                raise ModelCacheError(f"reserved key {k!r}")
        return {k: _enc(v) for k, v in o.items()}
    raise ModelCacheError(
        f"cannot serialize {type(o).__name__} in a model cache")


def _dec(o):
    if isinstance(o, list):
        return [_dec(v) for v in o]
    if isinstance(o, dict):
        if set(o) == {"__tuple__"}:
            return tuple(_dec(v) for v in o["__tuple__"])
        if set(o) == {"__complex__"}:
            return complex(*o["__complex__"])
        return {k: _dec(v) for k, v in o.items()}
    return o


def cache_key(geometry, bridge_kw) -> str:
    """Stable 16-hex key over the geometry and the bridge parameters.
    Canonical JSON (not pickle bytes): independent of class layout
    and interpreter, and it changes with MODEL_VERSION so a format
    bump can never hit a stale file."""
    doc = {"model_version": MODEL_VERSION,
           "geometry": geometry.to_dict(),
           "bridge_kw": _enc(dict(sorted(bridge_kw.items())))}
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def save_model(path, model) -> Path:
    """Write a MomBoardModel whose rz is a MultiRooftopZ."""
    from .rooftop import MultiRooftopZ
    ml = model.rz
    if not isinstance(ml, MultiRooftopZ):
        raise ModelCacheError(
            f"only MultiRooftopZ models are cacheable, got "
            f"{type(ml).__name__}")
    header = {
        "format": FORMAT, "model_version": MODEL_VERSION,
        "a": ml.a, "b": ml.b, "nx": ml.nx, "ny": ml.ny,
        "km": ml.km, "sigma": ml.sigma,
        "ifaces": list(ml.ifaces),
        "stack_layers": ml.stack.layers,
        "stack_iface": ml.stack.iface,
        "ports": model.ports, "meta": model.meta}
    arrays = {f"mask_{i}": np.asarray(r.mask, bool)
              for i, r in enumerate(ml.rz)}
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(
            fh, header=np.array(json.dumps(_enc(header))), **arrays)
    tmp.replace(path)            # atomic: no half-written cache
    return path


def load_model(path):
    """Read a model cache -> MomBoardModel (ModelCacheError if the
    file is not a current-version model)."""
    from .board import MomBoardModel
    from .rooftop import MultiRooftopZ
    from .shielded import Stack
    try:
        with np.load(path, allow_pickle=False) as z:
            header = _dec(json.loads(str(z["header"][()])))
            if header.get("format") != FORMAT:
                raise ModelCacheError(
                    f"{path}: not a {FORMAT} file")
            if header.get("model_version") != MODEL_VERSION:
                raise ModelCacheError(
                    f"{path}: model_version "
                    f"{header.get('model_version')!r} not supported "
                    f"(this reader: {MODEL_VERSION})")
            masks = [np.array(z[f"mask_{i}"], bool)
                     for i in range(len(header["ifaces"]))]
    except ModelCacheError:
        raise
    except Exception as e:      # truncated/corrupt/foreign file
        raise ModelCacheError(f"{path}: unreadable model cache ({e})")
    stack = Stack(header["stack_layers"], header["stack_iface"])
    ml = MultiRooftopZ(header["a"], header["b"], header["nx"],
                       header["ny"],
                       list(zip(header["ifaces"], masks)), stack,
                       km=header["km"], sigma=header["sigma"])
    return MomBoardModel(rz=ml, ports=header["ports"],
                         meta=header["meta"])
