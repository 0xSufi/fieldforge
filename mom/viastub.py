# SPDX-License-Identifier: Apache-2.0
"""Via through-stub + antipad v1 at truncation ports (p40 K4).

The sandwich bridge truncates a signal net where its via leaves the
modeled reference stack; physically the barrel continues - an
open-ended stub whose quarter-wave resonance sits squarely in the
Ka band (1.2 mm residual in FR-4 -> ~30 GHz). v1 attaches the
analytic continuation at each truncation port:

  - each dielectric span the residual barrel crosses = a coax-like
    TL segment: Z0 = eta0/(2 pi sqrt(er')) ln(r_anti/r_barrel),
    gamma = j (2 pi f / c) sqrt(er_complex);
  - each reference-plane crossing = a shunt C through the antipad
    annulus: C = 2 pi eps0 er t_plane / ln(r_anti/r_barrel)
    (coax capacitance of the plane-thickness section; pad-rim
    fringing NOT included - v1);
  - far end open (end-pad fringing C not included - v1).

Barrel radius convention: the PAD radius (diameter_nm/2), matching
the FDTD rasterizer's barrel stamp; antipad radius = drill/2 +
antipad_clear (the rasterizer's ANTIPAD_MM = 0.25 mm default).
Barrel conductor loss neglected (short stub, dielectric-dominated).

The stub enters the solved interior-port Y as a SHUNT on the port
diagonal (the stub hangs on the port node), or as a TERMINATION
when the via port itself is parasitic and gets reduced out.

Descriptor (built by board.board_to_mom_ml, meta['iport_stubs']):
  {"branches": [[("plane", er_real, t_m) | ("diel", er_real,
    t_m), ...], ...],           # each ordered truncation -> far end
   "r_barrel_m": float, "r_anti_m": float}
"""
from __future__ import annotations

import numpy as np

EPS0 = 8.8541878128e-12
C0 = 299792458.0
ETA0 = 376.730313668


def _branch_y(freq, events, r_b, r_a, tan_d, eps_fn=None):
    """Input admittance of one open-ended residual branch. Backward
    cascade from the open end: Yin = Y0 (YL + Y0 t)/(Y0 + YL t),
    t = tanh(gamma l); plane crossings add shunt jwC."""
    w = 2 * np.pi * freq
    lr = np.log(r_a / r_b)
    y = 0.0 + 0.0j                       # open far end
    for kind, er, t_m in reversed(events):
        if eps_fn is not None:
            er_c = complex(eps_fn(er, freq))
        elif tan_d:
            er_c = er * (1 - 1j * tan_d)
        else:
            er_c = complex(er)
        if kind == "plane":
            y = y + 1j * w * (2 * np.pi * EPS0 * er_c.real
                              * t_m / lr)
        else:
            z0 = ETA0 * lr / (2 * np.pi * np.sqrt(er_c.real))
            y0 = 1.0 / z0
            g = 1j * w * np.sqrt(er_c) / C0
            t = np.tanh(g * t_m)
            y = y0 * (y + y0 * t) / (y0 + y * t)
    return complex(y)


def stub_y(freq, stub, tan_d=None, eps_fn=None):
    """Total shunt admittance of a truncation port's residual
    barrel(s). eps_fn(er_base, freq) -> complex er overrides the
    constant-tan_d model (dispersive product path)."""
    if not stub or not stub.get("branches"):
        return 0.0 + 0.0j
    return sum(_branch_y(freq, br, stub["r_barrel_m"],
                         stub["r_anti_m"], tan_d, eps_fn)
               for br in stub["branches"])


def apply_stub_shunts(y, freq, stubs, tan_d=None, eps_fn=None):
    """Y' = Y + diag(Y_stub): the measurement-port form (signal
    enters at the port, the residual barrel hangs on the node).
    stubs: per-port list aligned with the Y ports (None = none)."""
    y = np.array(y, complex)
    for p, st in enumerate(stubs):
        if st:
            y[p, p] += stub_y(freq, st, tan_d, eps_fn)
    return y


def reduce_with_loads(y, keep, loads):
    """Terminate the ports NOT in `keep` with the shunt admittances
    in `loads` (aligned with y's ports; ignored for kept ports) and
    Schur-reduce: Y' = Y_AA - Y_AB (Y_BB + diag(Y_L))^-1 Y_BA."""
    y = np.asarray(y, complex)
    n = y.shape[0]
    keep = list(keep)
    drop = [p for p in range(n) if p not in keep]
    if not drop:
        return y[np.ix_(keep, keep)]      # still in the order asked for
    yaa = y[np.ix_(keep, keep)]
    yab = y[np.ix_(keep, drop)]
    yba = y[np.ix_(drop, keep)]
    ybb = y[np.ix_(drop, drop)].copy()
    for i, p in enumerate(drop):
        ybb[i, i] += loads[p]
    return yaa - yab @ np.linalg.solve(ybb, yba)
