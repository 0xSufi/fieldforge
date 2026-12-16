# SPDX-License-Identifier: Apache-2.0
"""P1.2-1 CPML gates.

Every scenario measures residual against an oversized reference domain
whose own echoes lie outside the time window (pyff.scenarios_cpml):

- plane wave, normal incidence      <= -60 dB
- cylindrical wave, 0..67 degrees   <= -60 dB at every probe
- CPML on 4x-stretched graded cells <= -60 dB
- all-face box: energy monotone above the float32 source-residue floor,
  final/peak <= 1e-6
- PEC stripline terminated into CPML (conductor-backed) <= -60 dB
"""
import pytest

from pyff.ffdtd import FfdtdUnavailable, load_lib

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module", autouse=True)
def cuda():
    try:
        load_lib()
    except FfdtdUnavailable as e:
        pytest.skip(str(e))


def test_normal_incidence():
    from pyff.scenarios_cpml import normal_incidence
    r = normal_incidence()
    assert r["reflection_db"] <= -60.0, r["reflection_db"]


def test_oblique_incidence():
    from pyff.scenarios_cpml import oblique_incidence
    r = oblique_incidence()
    assert r["worst_db"] <= -60.0, list(zip(r["angles_deg"],
                                            r["reflection_db"]))
    assert max(r["angles_deg"]) > 60.0  # the sweep actually reaches oblique


def test_graded_axis():
    from pyff.scenarios_cpml import graded_axis
    r = graded_axis()
    assert r["reflection_db"] <= -60.0, r["reflection_db"]


def test_energy_decay():
    from pyff.scenarios_cpml import energy_decay
    r = energy_decay()
    assert r["monotone"], r["energy"]
    assert r["final_over_peak"] <= 1e-6, r["final_over_peak"]


def test_stripline_termination():
    from pyff.scenarios_cpml import stripline_termination
    r = stripline_termination()
    assert r["reflection_db"] <= -60.0, r["reflection_db"]


def test_cpml_rejects_periodic_axis():
    import numpy as np

    from pyff.cpml import apply_cpml
    from pyff.ffdtd import FF3D
    from pyff.ffdtd_driver import grid_tables_from_lines

    tab = grid_tables_from_lines(*[np.arange(32.0)] * 3)
    s = FF3D(32, 32, 32, periodic=(1, 0, 0))
    s.set_dt(tab.dt_norm)
    with pytest.raises(AssertionError):
        apply_cpml(s, tab, depths=(8, 8, 0, 0, 0, 0))
    s.close()
