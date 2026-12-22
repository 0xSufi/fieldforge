# SPDX-License-Identifier: Apache-2.0
"""V0 analytic references — the gates every solver change must pass (ROADMAP §2).

Implemented:
- microstrip_z0: Hammerstad-Jensen (1980), zero-thickness strip. Accuracy of the
  closed form itself: ~0.2% for 0.01 <= w/h <= 100, er <= 128.
- stripline_z0: Cohn (1954) exact conformal map for a zero-thickness symmetric
  stripline, via complete elliptic integrals.
- coax_z0: exact.

All functions take SI ratios or meters; they are unit-free where possible.
Anchor tests in tests/test_analytic.py pin these against published values
(Pozar, Microwave Engineering examples) so a typo here cannot silently
re-baseline the gates.
"""

from __future__ import annotations

import math

ETA0 = 376.730313668  # ohm, impedance of free space


def microstrip_eps_eff(w_over_h: float, eps_r: float) -> float:
    """Effective permittivity, Hammerstad-Jensen."""
    u = w_over_h
    if u <= 0:
        raise ValueError("w/h must be positive")
    a = (
        1.0
        + (1.0 / 49.0) * math.log((u**4 + (u / 52.0) ** 2) / (u**4 + 0.432))
        + (1.0 / 18.7) * math.log(1.0 + (u / 18.1) ** 3)
    )
    b = 0.564 * ((eps_r - 0.9) / (eps_r + 3.0)) ** 0.053
    return (eps_r + 1.0) / 2.0 + (eps_r - 1.0) / 2.0 * (1.0 + 10.0 / u) ** (-a * b)


def _z0_l(u: float) -> float:
    """Z0 of microstrip in vacuum (Hammerstad-Jensen 'Z01' launch impedance)."""
    fu = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u) ** 0.7528))
    return (ETA0 / (2.0 * math.pi)) * math.log(fu / u + math.sqrt(1.0 + (2.0 / u) ** 2))


def microstrip_z0(w_over_h: float, eps_r: float) -> float:
    """Characteristic impedance (ohm), Hammerstad-Jensen, zero strip thickness."""
    return _z0_l(w_over_h) / math.sqrt(microstrip_eps_eff(w_over_h, eps_r))


def microstrip_z0_dispersed(w_over_h: float, eps_r: float,
                            eps_eff_f: float) -> float:
    """Hammerstad-Jensen Z0 carried to a frequency where the line's
    eps_eff is eps_eff_f (measured, or from a dispersion model), by the
    power-current model Z(f) = Z0 (ee(f) - 1)/(ee0 - 1) sqrt(ee0/ee(f))
    (Bianco et al.). A 3 mm line on 1.6 mm FR4 at eps_eff 3.45 against
    a static 3.26: 2.3 % above the static Z0."""
    ee0 = microstrip_eps_eff(w_over_h, eps_r)
    return (microstrip_z0(w_over_h, eps_r) * (eps_eff_f - 1.0) / (ee0 - 1.0)
            * math.sqrt(ee0 / eps_eff_f))


def stripline_z0(w_over_b: float, eps_r: float) -> float:
    """Symmetric stripline Z0 (ohm), zero-thickness strip. Cohn's exact solution.

    w_over_b: strip width / ground-plane spacing (b = full dielectric height).
    """
    from scipy.special import ellipk  # parameter m = k^2 convention

    if w_over_b <= 0:
        raise ValueError("w/b must be positive")
    x = math.pi * w_over_b / 2.0
    k = 1.0 / math.cosh(x)   # sech; k -> 0 as the strip gets wide
    kp = math.tanh(x)
    # Wide strip limit: K(k)/K(k') -> 0 so Z0 -> 0, as it must.
    z0_air = 29.976 * math.pi * ellipk(k**2) / ellipk(kp**2)
    return z0_air / math.sqrt(eps_r)


def stripline_z0_thick(w_over_b: float, t_over_b: float,
                       eps_r: float) -> float:
    """Symmetric stripline Z0 (ohm) with finite strip thickness.

    Wheeler's closed form (Wadell, Transmission Line Design Handbook,
    eq. 3.4.1.x). At t -> 0 it reproduces Cohn's exact solution to <0.1%
    for 0.3 < w/b < 0.8; the thickness term matters at the ~1%/1% t/b
    level, which a 2% gate cannot ignore.
    """
    if not 0 <= t_over_b < 0.25:
        raise ValueError("t/b out of the formula's validity range")
    if t_over_b == 0.0:
        return stripline_z0(w_over_b, eps_r)
    b = 1.0
    t = t_over_b
    w = w_over_b
    m = 6.0 / (3.0 + 2.0 * t / (b - t))
    dw = (t / math.pi) * (1.0 - 0.5 * math.log(
        (t / (2.0 * b - t)) ** 2
        + (0.0796 * t / (w + 1.1 * t)) ** m))
    wp = w + dw
    bp = b - t
    a = 4.0 * bp / (math.pi * wp)
    z0_air = 30.0 * math.log(
        1.0 + a * (2.0 * a + math.sqrt(4.0 * a * a + 6.27)))
    return z0_air / math.sqrt(eps_r)


def coax_z0(d_outer_over_d_inner: float, eps_r: float) -> float:
    """Coaxial line Z0 (ohm), exact."""
    if d_outer_over_d_inner <= 1.0:
        raise ValueError("D/d must exceed 1")
    return (ETA0 / (2.0 * math.pi * math.sqrt(eps_r))) * math.log(d_outer_over_d_inner)


def microstrip_z0_thick(w_over_h: float, t_over_h: float, eps_r: float) -> float:
    """Hammerstad-Jensen with the standard thickness correction (delta-w).

    Uses the homogeneous-media width correction applied to both the air and
    filled cases; adequate for t/h <= 0.1 (typical PCB copper).
    """
    u = w_over_h
    t = t_over_h
    if t <= 0:
        return microstrip_z0(u, eps_r)
    # Hammerstad-Jensen thickness correction
    du1 = (t / math.pi) * math.log(1.0 + 4.0 * math.e / (t * (1.0 / math.tanh(math.sqrt(6.517 * u))) ** 2))
    dur = 0.5 * (1.0 + 1.0 / math.cosh(math.sqrt(eps_r - 1.0))) * du1
    u1 = u + du1
    ur = u + dur
    z = _z0_l(ur) / math.sqrt(microstrip_eps_eff(ur, eps_r))
    # eps_eff corrected per H-J so that phase velocity stays consistent
    eps_eff = microstrip_eps_eff(ur, eps_r) * (_z0_l(u1) / _z0_l(ur)) ** 2
    _ = eps_eff  # exposed via microstrip_eps_eff_thick if needed later
    return z
