# SPDX-License-Identifier: Apache-2.0
"""Resonator-Q machinery smoke (full gate lives in gen_p12_q.py -
two 120k-step GPU runs per length are report-time, not CI-time)."""
import numpy as np
import pytest

from pyff.ffdtd import FfdtdUnavailable, load_lib

pytestmark = pytest.mark.cuda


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


def test_v3_closes_wheeler_gate():
    """ITEM-3 CLOSURE: alpha within 10% of closed-form Wheeler at BOTH
    resonator lengths with the calibrated v3 edge damping (gamma=3.35).
    Shortened windows (60k) for CI; the report uses 120k."""
    import numpy as np

    from pyff.msl_sibc import wheeler_alpha_c
    from pyff.resonator_q import alpha_from_q, q_from_ringdown, ring_down
    for L in (250, 350):
        tr, dt_s, f0 = ring_down(L, 5.8e7, 60000, edge_gamma=3.35)
        Q, fr = q_from_ringdown(tr, dt_s, f0, fit_skip=6000)
        trc, _, _ = ring_down(L, 5.8e7 * 1e6, 60000, edge_gamma=3.35)
        Qc, _ = q_from_ringdown(trc, dt_s, f0, fit_skip=6000)
        ratio = alpha_from_q(L, Q, Qc) / float(
            wheeler_alpha_c(np.array([fr]))[0])
        print(f"L={L}: alpha/Wheeler {ratio:.3f}")
        assert 0.90 <= ratio <= 1.10, (L, ratio)
