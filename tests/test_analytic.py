# SPDX-License-Identifier: Apache-2.0
"""V0 analytic gates pinned to published anchor values.

Anchors are from Pozar, *Microwave Engineering* (4th ed.) worked examples and
exact closed forms, so a regression here means the formulas changed, not the
references.
"""
import math

import pytest

from pyff.analytic import (
    coax_z0,
    microstrip_eps_eff,
    microstrip_z0,
    microstrip_z0_thick,
    stripline_z0,
)


class TestCoax:
    def test_exact_value(self):
        # Z0 = 59.9585... * ln(D/d) for air line
        assert coax_z0(math.e, 1.0) == pytest.approx(59.9585, abs=0.001)

    def test_50ohm_air(self):
        assert coax_z0(2.302, 1.0) == pytest.approx(50.0, rel=0.005)

    def test_rejects_bad_ratio(self):
        with pytest.raises(ValueError):
            coax_z0(0.9, 1.0)


class TestMicrostrip:
    def test_pozar_duroid_50ohm(self):
        """Pozar ex. 3.7: er=2.20, w/d=3.081 -> 50 ohm design."""
        assert microstrip_z0(3.081, 2.20) == pytest.approx(50.0, rel=0.015)

    def test_fr4_rule_of_thumb(self):
        """3.0 mm on 1.6 mm FR4 (er 4.3) is the canonical ~50 ohm line."""
        assert microstrip_z0(3.0 / 1.6, 4.3) == pytest.approx(50.0, rel=0.03)

    def test_eps_eff_bounds(self):
        """eps_eff must lie between air and substrate for any geometry."""
        for u in (0.1, 0.5, 1.0, 2.0, 10.0):
            for er in (2.2, 4.3, 9.8):
                ee = microstrip_eps_eff(u, er)
                assert 1.0 < ee < er

    def test_z0_monotonic_in_width(self):
        z = [microstrip_z0(u, 4.3) for u in (0.2, 0.5, 1.0, 2.0, 5.0)]
        assert z == sorted(z, reverse=True)

    def test_thickness_correction_lowers_z0(self):
        """Finite strip thickness widens the effective strip -> lower Z0."""
        thin = microstrip_z0(2.0, 4.3)
        thick = microstrip_z0_thick(2.0, 0.035 / 1.6, 4.3)
        assert thick < thin
        assert thick == pytest.approx(thin, rel=0.05)  # small correction, not a jump


class TestStripline:
    def test_pozar_stripline_50ohm(self):
        """Pozar ex. 3.5: er=2.20, b=0.32 cm, w=0.266 cm -> ~50 ohm.

        Pozar's own w/b uses an approximate synthesis formula; Cohn exact for
        t=0 lands within ~2%.
        """
        assert stripline_z0(0.266 / 0.32, 2.20) == pytest.approx(50.0, rel=0.02)

    def test_z0_monotonic_in_width(self):
        z = [stripline_z0(r, 4.3) for r in (0.2, 0.5, 1.0, 2.0, 4.0)]
        assert z == sorted(z, reverse=True)

    def test_scales_as_inverse_sqrt_er(self):
        assert stripline_z0(1.0, 4.0) == pytest.approx(stripline_z0(1.0, 1.0) / 2.0, rel=1e-9)
