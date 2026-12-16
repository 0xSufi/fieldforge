# SPDX-License-Identifier: Apache-2.0
"""Refactor gate: the board bridge, the product CLI and the FDTD
material rasterizer still compute what they did at 9336ec5 (the tree
before the quality-plan refactors) - validation/golden/mom_goldens.npz,
generator validation/gen_golden_mom.py.

Default mode is portable (other numpy/BLAS builds move S by ~1e-11).
FF_GOLDEN_STRICT=1 demands 1e-12 + exact reports; that is the gate to
run on the banking box before and after touching mom/board.py,
mom/cli.py or pyff/ffdtd_solver.py."""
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


@pytest.mark.parametrize("part", ["bridge", "cli", "raster"])
def test_matches_pre_refactor_golden(golden, part):
    current = gg.compute(parts=(part,))
    want = {k: v for k, v in golden.items() if k.startswith(part + "/")}
    assert want, f"no golden entries for {part}"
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
