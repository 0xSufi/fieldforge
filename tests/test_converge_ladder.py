# SPDX-License-Identifier: Apache-2.0
"""P2 item 4: the SHARED refinement-ladder core (pyff.converge.ladder).

Pure-python unit coverage for the logic whose inline gauntlet copy bit
twice (dB/fixed-nsteps metrics, stale-collector re-read)."""
import numpy as np

from pyff.converge import ladder

F = np.linspace(0.5e9, 3e9, 32)


def _eval_from_deltas(deltas):
    """Scripted evaluator: level L's column differs from L-1 by
    exactly deltas[L-1] (flat across the band)."""
    cols = [np.full((32, 2), 0.5)]
    for d in deltas:
        cols.append(cols[-1] + d)

    def eval_level(lvl):
        return {"freq": F, "slin": cols[lvl], "cells": 1000 * (lvl + 1)}
    return eval_level


def test_converges_at_tolerance_with_2x_bound():
    r = ladder(_eval_from_deltas([0.10, 0.02]), 3, tol_lin=0.03,
               progress=lambda m: None)
    assert r["converged"] and len(r["levels"]) == 3
    assert r["bound_lin"] == 0.04              # 2x the last delta
    assert r["levels"][1]["delta_lin"] == 0.10
    assert r["levels"][2]["cells"] == 3000     # meta passthrough


def test_not_converged_diagnostic():
    r = ladder(_eval_from_deltas([0.5, 0.4]), 3, tol_lin=0.03,
               progress=lambda m: None)
    assert not r["converged"] and r["bound_lin"] is None
    assert "0.4" in r["diagnostic"]


def test_escalation_guard_blocks_garbage():
    # delta 0.4 at the guard level >= escalate_if_below: deepest level
    # must NOT run (3 levels evaluated, not 4)
    r = ladder(_eval_from_deltas([0.5, 0.4, 0.01]), 4, tol_lin=0.03,
               escalate_max=3, escalate_if_below=0.06,
               progress=lambda m: None)
    assert not r["converged"] and len(r["levels"]) == 3


def test_escalation_guard_admits_slow_tail():
    # delta 0.045 in [tol, 2x tol): the deepest level runs and converges
    r = ladder(_eval_from_deltas([0.10, 0.045, 0.01]), 4, tol_lin=0.03,
               escalate_max=3, escalate_if_below=0.06,
               progress=lambda m: None)
    assert r["converged"] and len(r["levels"]) == 4
    assert r["bound_lin"] == 0.02


def test_band_filter_ignores_out_of_band_deltas():
    base = np.full((32, 2), 0.5)
    wild = base.copy()
    wild[F > 2.9e9] += 5.0                     # out of the 0.5-2.5 band
    wild += 0.01
    cols = [base, wild]

    def eval_level(lvl):
        return {"freq": F, "slin": cols[lvl]}
    r = ladder(eval_level, 2, tol_lin=0.03, band=(0.5e9, 2.5e9),
               progress=lambda m: None)
    assert r["converged"] and r["levels"][1]["delta_lin"] == 0.01
