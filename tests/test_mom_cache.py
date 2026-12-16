# SPDX-License-Identifier: Apache-2.0
"""Versioned cache formats (quality plan, phase 1): the geometry cache
(pyff.geomcache), the bridged-model cache (mom.modelio) and the one-way
pickle migrator (mom.migrate_cache).

The property that matters: a cache round trip is EXACT - same
BoardGeometry, same model, bit-identical S - and nothing on the
product path unpickles a user file."""
import gzip
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "validation"))

import gen_p38_thick_board as tb  # noqa: E402
from mom.board import board_to_mom_ml, solve_iports  # noqa: E402
from mom.cli import main as cli_main  # noqa: E402
from mom.migrate_cache import migrate  # noqa: E402
from mom.migrate_cache import main as migrate_main  # noqa: E402
from mom.modelio import (ModelCacheError, cache_key,  # noqa: E402
                         load_model, save_model)
from mom.touchstone import read_touchstone  # noqa: E402
from pyff.geomcache import (GeometryCacheError,  # noqa: E402
                            load_geometry_cache,
                            save_geometry_cache)

pytestmark = pytest.mark.mom


@pytest.fixture(scope="module")
def geom():
    return tb.thru_geom(12.0)


@pytest.fixture(scope="module")
def model(geom):
    return board_to_mom_ml(geom, cells_per_w=4, sigma=5.8e7,
                           tan_d=0.02)


# ---------------- geometry cache ----------------

@pytest.mark.parametrize("fname", ["g.ffgeo.json", "g.ffgeo.json.gz"])
def test_geometry_cache_roundtrip_exact(tmp_path, geom, fname):
    g2 = tb.thru_geom(20.0)
    p = save_geometry_cache(tmp_path / fname, {"b": geom, "a": g2})
    back = load_geometry_cache(p)
    assert list(back) == ["b", "a"]       # entry order is preserved
    assert back["b"] == geom and back["a"] == g2
    opener = gzip.open if fname.endswith(".gz") else open
    with opener(p, "rt") as fh:
        doc = json.load(fh)
    assert doc["format"] == "fieldforge-geometry-cache"
    assert doc["cache_version"] == 1
    assert doc["geometries"]["b"]["schema_version"] >= 1


def test_geometry_cache_accepts_bare_geometry_json(tmp_path, geom):
    p = tmp_path / "solo.json"
    geom.to_json(p)
    assert load_geometry_cache(p) == {"solo": geom}


def test_geometry_cache_rejects_wrong_files(tmp_path, geom):
    p = save_geometry_cache(tmp_path / "g.ffgeo.json", {"x": geom})
    doc = json.loads(p.read_text())
    doc["cache_version"] = 99
    p.write_text(json.dumps(doc))
    with pytest.raises(GeometryCacheError, match="cache_version 99"):
        load_geometry_cache(p)
    q = tmp_path / "other.json"
    q.write_text('{"hello": 1}')
    with pytest.raises(GeometryCacheError, match="not a"):
        load_geometry_cache(q)
    with pytest.raises(GeometryCacheError, match="migrate_cache"):
        load_geometry_cache(tmp_path / "old.pkl")
    with pytest.raises(GeometryCacheError, match="BoardGeometry"):
        save_geometry_cache(tmp_path / "bad.json", {"x": 3})


# ---------------- bridged-model cache ----------------

def test_model_cache_roundtrip_exact(tmp_path, model):
    p = save_model(tmp_path / "m.npz", model)
    m2 = load_model(p)
    assert m2.meta == model.meta
    assert m2.ports == model.ports
    # JSON has no tuple: iports must come back as the tuples the
    # solver and the mixed-mode pairing index into
    assert all(type(a) is type(b) for a, b in
               zip(model.meta["iports"], m2.meta["iports"]))
    assert m2.rz.stack == model.rz.stack
    assert m2.rz.ifaces == model.rz.ifaces and m2.rz.n == model.rz.n
    for a, b in zip(model.rz.rz, m2.rz.rz):
        assert np.array_equal(a.mask, b.mask)
        assert np.array_equal(a.ix, b.ix)
        assert np.array_equal(a.jy, b.jy)
    s1, _ = solve_iports(model, 2e9)
    s2, _ = solve_iports(m2, 2e9)
    assert np.array_equal(np.asarray(s1), np.asarray(s2))  # bitwise


def test_model_cache_is_not_a_pickle(tmp_path, model):
    p = save_model(tmp_path / "m.npz", model)
    with np.load(p, allow_pickle=False) as z:   # would raise on objects
        assert "header" in z.files and "mask_0" in z.files
        assert all(z[k].dtype != object for k in z.files)


def test_model_cache_rejects_wrong_files(tmp_path, model):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a zip")
    with pytest.raises(ModelCacheError, match="unreadable"):
        load_model(bad)
    hdr = {"format": "fieldforge-mom-model", "model_version": 99}
    np.savez(tmp_path / "v99.npz", header=np.array(json.dumps(hdr)))
    with pytest.raises(ModelCacheError, match="model_version 99"):
        load_model(tmp_path / "v99.npz")
    np.savez(tmp_path / "foreign.npz", header=np.array("{}"))
    with pytest.raises(ModelCacheError, match="not a"):
        load_model(tmp_path / "foreign.npz")


def test_cache_key_tracks_geometry_and_params(geom):
    kw = dict(cells_per_w=4, dx_mm=None, sigma=5.8e7, tan_d=0.02)
    k = cache_key(geom, kw)
    assert k == cache_key(tb.thru_geom(12.0), dict(reversed(kw.items())))
    assert k != cache_key(tb.thru_geom(12.5), kw)
    assert k != cache_key(geom, {**kw, "cells_per_w": 5})
    assert len(k) == 16 and int(k, 16) >= 0


# ---------------- CLI on the new formats ----------------

def _cli(tmp_path, cache, *extra):
    return cli_main([str(cache), "--name", "tiny", "--band", "2:2",
                     "--gpu", "off", "--cells-per-w", "4",
                     "--out", str(tmp_path), *extra])


def test_cli_bridge_cache_hit_is_bit_identical(tmp_path, geom, capsys):
    cache = save_geometry_cache(tmp_path / "tiny.ffgeo.json.gz",
                                {"tiny": geom})
    assert _cli(tmp_path, cache) == 0
    assert "bridge cache hit" not in capsys.readouterr().out
    files = list((tmp_path / ".bridge_cache").iterdir())
    assert [f.suffix for f in files] == [".npz"]
    _f, s_cold = read_touchstone(tmp_path / "tiny.s2p", 2)
    assert _cli(tmp_path, cache) == 0
    assert "bridge cache hit" in capsys.readouterr().out
    _f, s_warm = read_touchstone(tmp_path / "tiny.s2p", 2)
    assert np.array_equal(s_cold, s_warm)
    # a corrupt cache file is ignored and rebuilt, never trusted
    files[0].write_bytes(b"garbage")
    assert _cli(tmp_path, cache) == 0
    assert "bridge cache ignored" in capsys.readouterr().out
    _f, s_again = read_touchstone(tmp_path / "tiny.s2p", 2)
    assert np.array_equal(s_cold, s_again)


def test_cli_refuses_pickle_input(tmp_path, geom):
    pkl = tmp_path / "tiny.pkl"
    pkl.write_bytes(pickle.dumps({"tiny": geom}))
    with pytest.raises(SystemExit) as ei:
        _cli(tmp_path, pkl)
    assert "migrate_cache" in str(ei.value)


# ---------------- one-way migrator ----------------

def test_migrate_geometry_pickle_then_solve(tmp_path, geom):
    pkl = tmp_path / "tiny.pkl"
    pkl.write_bytes(pickle.dumps({"tiny": geom}))
    out = migrate(pkl)
    assert out.name == "tiny.ffgeo.json.gz"
    assert load_geometry_cache(out) == {"tiny": geom}
    assert _cli(tmp_path, out) == 0
    # a bare (non-dict) BoardGeometry pickle is keyed by its stem
    solo = tmp_path / "solo.pkl"
    solo.write_bytes(pickle.dumps(geom))
    assert load_geometry_cache(migrate(solo)) == {"solo": geom}


def test_migrate_model_pickle(tmp_path, model):
    pkl = tmp_path / "m-0123.pkl"
    pkl.write_bytes(pickle.dumps(model))
    out = migrate(pkl, tmp_path / "conv")
    assert out == tmp_path / "conv" / "m-0123.npz"
    assert load_model(out).meta == model.meta


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned > /dev/null",))


def test_migrate_refuses_foreign_pickles(tmp_path, capsys):
    evil = tmp_path / "evil.pkl"
    evil.write_bytes(pickle.dumps(_Evil()))
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        migrate(evil)
    other = tmp_path / "other.pkl"
    other.write_bytes(pickle.dumps({"a": 1}))
    with pytest.raises(ValueError, match="not a BoardGeometry"):
        migrate(other)
    assert migrate_main([str(evil), str(other)]) == 1
    assert "FAILED" in capsys.readouterr().err
