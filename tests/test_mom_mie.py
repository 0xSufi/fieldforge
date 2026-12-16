# SPDX-License-Identifier: Apache-2.0
"""Mie reference sanity: known PEC-sphere backscatter values."""
import numpy as np
import pytest

from mom.mie import pec_sphere_backscatter

pytestmark = pytest.mark.mom


def test_resonance_peak():
    # classic first resonance: sigma/pi a^2 ~ 3.66 near ka = 1.02
    kas = np.linspace(0.8, 1.3, 51)
    v = [pec_sphere_backscatter(k) for k in kas]
    assert 3.5 < max(v) < 3.8
    assert 0.95 < kas[int(np.argmax(v))] < 1.1


def test_optical_limit():
    # geometric optics: sigma/pi a^2 -> 1 for large ka (oscillating)
    v = [pec_sphere_backscatter(k) for k in np.linspace(15, 20, 21)]
    assert 0.8 < np.mean(v) < 1.2


def test_rayleigh_limit():
    # Rayleigh: sigma/pi a^2 = 9 (ka)^4 for small ka
    ka = 0.1
    v = pec_sphere_backscatter(ka)
    assert abs(v / (9 * ka ** 4) - 1) < 0.05
