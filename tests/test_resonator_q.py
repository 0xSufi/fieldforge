# SPDX-License-Identifier: Apache-2.0
"""Resonator-Q machinery smoke (full gate lives in gen_p12_q.py -
two 120k-step GPU runs per length are report-time, not CI-time)."""
import numpy as np
import pytest

from pyff.ffdtd import FfdtdUnavailable, load_lib


@pytest.fixture(scope="module", autouse=True)
def cuda():
    try:
        load_lib()
    except FfdtdUnavailable as e:
        pytest.skip(str(e))


def test_ringdown_machinery():
    from pyff.resonator_q import q_from_ringdown, ring_down
    tr, dt_s, f0 = ring_down(150, 5.8e7, 30000)
    Q, fr = q_from_ringdown(tr, dt_s, f0, fit_skip=6000)
    assert 0.6 * f0 < fr < 1.5 * f0        # found a resonance near predict
    assert 100 < Q < 1e5, Q                # sane Q from the slope fit
    # control must ring far cleaner than copper
    trc, _, _ = ring_down(150, 5.8e7 * 1e6, 30000)
    Qc, _ = q_from_ringdown(trc, dt_s, f0, fit_skip=6000)
    assert Qc > 3 * Q, (Q, Qc)
