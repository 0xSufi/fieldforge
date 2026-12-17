# SPDX-License-Identifier: Apache-2.0
"""Refactor gate: the board bridge, the product CLI, the FDTD material
rasterizer and the board mesh-spec builder still compute what they did
at 9336ec5 (the tree before the quality-plan refactors) -
validation/golden/mom_goldens.npz, generator
validation/gen_golden_mom.py. Error paths are gated too: the message
each bad input produces is part of the golden.

Default mode is portable: another BLAS kernel moves S by under 1e-8,
except in the two cases that end in an iteration (see ITERATIVE in the
generator).
FF_GOLDEN_STRICT=1 demands 1e-12 + exact reports; that is the gate to
run on the banking box before and after touching mom/board.py,
mom/cli.py, pyff/ffdtd_solver.py or pyff/board_sim.py."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "validation"))

import gen_golden_mom as gg  # noqa: E402

pytestmark = pytest.mark.mom

STRICT = os.environ.get("FF_GOLDEN_STRICT") == "1"


@pytest.fixture(scope="module")
def golden():
    return gg.load()


# golden key groups written by each generator part
GROUPS = {"bridge": ("bridge", "bridge_err"), "cli": ("cli", "cli_err"),
          "raster": ("raster",), "simspec": ("simspec",)}


@pytest.mark.parametrize("part", list(gg.PARTS))
def test_matches_pre_refactor_golden(golden, part):
    current = gg.compute(parts=(part,))
    want = {k: v for k, v in golden.items()
            if k.split("/")[0] in GROUPS[part]}
    assert want, f"no golden entries for {part}"
    assert {k.split("/")[0] for k in current} == set(GROUPS[part])
    problems, stats = gg.compare(want, current, strict=STRICT)
    assert not problems, "\n".join(problems[:20])
    assert stats["numeric_arrays"] > 0


def test_golden_covers_every_case(golden):
    """A case added to the generator without re-banking must fail
    loudly, not silently go uncompared."""
    keys = {k.split("/")[1] for k in golden if k.startswith("bridge/")}
    assert keys == set(gg.bridge_cases())
    keys = {k.split("/")[1] for k in golden if k.startswith("cli/")}
    assert keys == set(gg.cli_cases())
    keys = {k.split("/")[1] for k in golden if k.startswith("bridge_err/")}
    assert keys == set(gg.bridge_error_cases())
    keys = {k.split("/")[1] for k in golden if k.startswith("cli_err/")}
    assert keys == set(gg.cli_error_cases())
    assert set(GROUPS) == set(gg.PARTS)
    assert {k.split("/")[0] for k in golden} == {
        g for gs in GROUPS.values() for g in gs}


def test_every_error_case_really_errors(golden):
    """An error golden that says 'NO ERROR' would pin the absence of a
    check."""
    for k, v in golden.items():
        if k.split("/")[0] in ("bridge_err", "cli_err"):
            assert "NO ERROR" not in str(v[()]), k


def _nudged(golden, key, delta):
    out = dict(golden)
    out[key] = golden[key] + delta
    return out


def test_portable_tolerance_is_loose_only_where_it_must_be(golden):
    """Each iterative case may move within its own bound and no
    further; every other case is held to 1e-8; strict allows none."""
    keys = [k for k in golden if k.startswith("cli/") and k.endswith("/s")]
    assert len(keys) > 5
    assert {k for k in keys if gg._iterative(k)} \
        == {c + "s" for c in gg.ITERATIVE}
    for k in keys:
        lim = gg._iterative(k).get("s", gg.S_TOL_PORTABLE)
        for scale, ok in ((0.5, True), (2.0, False)):
            found = gg.compare(golden, _nudged(golden, k, scale * lim),
                               strict=False)[0]
            assert (not found) is ok, (k, scale)
        assert gg.compare(golden, _nudged(golden, k, 0.5 * lim),
                          strict=True)[0], k


def test_portable_report_fields_stay_bounded(golden):
    import json

    import numpy as np

    def with_report(case, edit):
        k = f"cli/{case}/json"
        rep = json.loads(str(golden[k][()]))
        edit(rep)
        return gg.compare(golden, {**golden,
                                   k: np.array(json.dumps(rep))},
                          strict=False)[0]

    def spectral(field, fn):
        def edit(rep):
            info = rep["spectral_info"][0]
            info[field] = [fn(v) for v in info[field]]
        return edit

    assert not with_report("cli_spectral",
                           spectral("iters", lambda n: int(1.5 * n)))
    assert with_report("cli_spectral",
                       spectral("iters", lambda n: 3 * n))
    assert with_report("cli_spectral",
                       spectral("relres", lambda r: 3e-7))
    # everything that is not an iteration residue is still exact
    assert with_report("cli_spectral",
                       lambda r: r.update(n_dofs=r["n_dofs"] + 1))
    assert with_report("cli_fit", lambda r: r.update(band_mode="x"))
    assert with_report("cli_fit", lambda r: r.update(recip=1e-3))
    assert with_report("cli_cached", lambda r: r.update(recip=1e-5))


def test_spectral_converges_to_the_dense_golden(golden, monkeypatch):
    """The sharp, machine-independent check behind the loose portable
    bound on cli_spectral: the same board and frequency as cli_cached,
    converged to 1e-10 instead of the product's 1e-7, lands on the
    banked DENSE solve (measured 4e-10)."""
    import numpy as np

    import mom.spectral as sp
    cases = gg.cli_cases()
    board, name, args = cases["cli_spectral"]
    assert (board, name) == cases["cli_cached"][:2]
    assert args == cases["cli_cached"][2] + ["--solver", "spectral"]
    solve = sp.solve_iports_spectral
    monkeypatch.setattr(
        sp, "solve_iports_spectral",
        lambda m, f, **k: solve(m, f, **{**k, "tol": 1e-10}))
    monkeypatch.setattr(gg, "cli_cases",
                        lambda: {"cli_spectral": cases["cli_spectral"]})
    out = {}
    gg.run_cli(out)
    err = np.max(np.abs(out["cli/cli_spectral/s"]
                        - golden["cli/cli_cached/s"]))
    assert err <= 1e-8
