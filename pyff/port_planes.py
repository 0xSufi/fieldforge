# SPDX-License-Identifier: Apache-2.0
"""Where the GPU FDTD ports measure, and moving the result back.

A port's V and I only describe the line mode away from the feed. The
feed is one column under the trace; two cells from it (0.3 mm on a
1.6 mm board) its near field makes S non-reciprocal by 1-3 % and reads
as ~6 ps of line that is not there, per port
(validation/reports/p43_port_planes.json).

So each port measures at two planes 2.5 h and 4 h in, as far as the
line really is uniform - read off the rasterized board, not assumed -
and the waves are carried back to the plane two cells from the feed,
which stays the reference plane of every result. The line constants for
that come from the two planes themselves: between them
    V1 - V2 = tanh-form of jw L (I1 + I2) d/2,   same with C for I,
fitted over the band. Ports side by side (a differential pair) are one
coupled line: L and C are matrices over the group."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

CLEAR_H = 1.5               # nearer than this, the feed still shows
NEAR = 2                    # cells: the reference plane (and fallback)
D1_H, D2_H = 2.5, 4.0       # measuring planes, in board heights
END_H = 1.5                 # kept clear of the end of the uniform part
MAX_PORT_ENTRIES = 16       # yee3d_ports.cu
PROBE = 1000                # number offset of a port's second plane


@dataclass
class PortPlane:
    """One port's plan. near/p1/p2 are cells from the feed node."""
    number: int
    p1: int
    p2: int                 # 0 = single-plane fallback at p1 == NEAR
    uniform_mm: float
    height_mm: float
    group: tuple            # port numbers of its coupled line
    d_mm: tuple = ()        # node distances from the feed: ref, p1, p2
    h_mm: tuple = ()        # distances of the I samples at p1, p2


def _feed(gp, lx, ly):
    """(axis, sign, feed index along the axis, lateral centre)."""
    axis = 0 if gp.direction[1] == "x" else 1
    sign = 1 if gp.direction[0] == "+" else -1
    line, at = (lx, gp.x_mm) if axis == 0 else (ly, gp.y_mm)
    i = int(np.argmin(np.abs(line - at)))
    return axis, sign, (i if sign > 0 else i - 1)


def uniform_cells(gp, mat, lx, ly, lz):
    """Cells from the feed over which the cross-section around the
    trace (3 heights to each side, reference plane included) does not
    change. mat: the rasterized board WITHOUT port columns."""
    axis, sign, i = _feed(gp, lx, ly)
    h = abs(gp.z_hi_mm - gp.z_lo_mm)
    perp, pc = (ly, gp.y_mm) if axis == 0 else (lx, gp.x_mm)
    half = gp.width_mm / 2 + 3 * h
    lat = np.where(np.abs(perp - pc) <= half)[0]
    z0, z1 = sorted((gp.z_lo_mm, gp.z_hi_mm))
    if gp.z_lo_mm < gp.z_hi_mm:
        z0 -= 3 * h
    else:
        z1 += 3 * h
    eps = 1e-6
    ks = np.where((lz >= z0 - eps) & (lz <= z1 + eps))[0]
    m = mat if axis == 0 else mat.transpose(1, 0, 2)
    sec = m[:, lat[0]:lat[-1] + 1, ks[0]:ks[-1] + 1]
    ref = sec[i + sign * NEAR]
    n = 0
    while 0 < i + sign * (n + 1) < len(sec) - 1 and np.array_equal(
            sec[i + sign * (n + 1)], ref):
        n += 1
    return n


def _cells_to_next_feed(gp, ports, lx, ly):
    """Cells from gp's feed to the nearest other feed ahead of it in
    the same strip of board: copper may run on past a port, the wave
    does not."""
    axis, sign, i = _feed(gp, lx, ly)
    h = abs(gp.z_hi_mm - gp.z_lo_mm)
    line = lx if axis == 0 else ly
    best = len(line)
    for q in ports:
        side = q.y_mm - gp.y_mm if axis == 0 else q.x_mm - gp.x_mm
        if q is gp or abs(side) > gp.width_mm / 2 + 3 * h:
            continue
        at = q.x_mm if axis == 0 else q.y_mm
        ahead = sign * (int(np.argmin(np.abs(line - at))) - i)
        if ahead > 1:
            best = min(best, ahead)
    return best


def _groups(ports, lx, ly):
    """Port numbers -> tuple of ports launched side by side: same
    direction and layer, feeds level, centres within w + 4 h."""
    info = {p.number: (_feed(p, lx, ly), p) for p in ports}
    out = {}
    for n, (f, p) in info.items():
        h = abs(p.z_hi_mm - p.z_lo_mm)
        mates = []
        for m, (g, q) in info.items():
            side = abs(p.y_mm - q.y_mm) if f[0] == 0 \
                else abs(p.x_mm - q.x_mm)
            if (g == f and abs(q.z_lo_mm - p.z_lo_mm) < 1e-6
                    and side <= (p.width_mm + q.width_mm) / 2 + 4 * h):
                mates.append(m)
        out[n] = tuple(sorted(mates))
    return out


def plan(ports, mat, lx, ly, lz):
    """[PortPlane] for GpuPorts on a rasterized board."""
    lx, ly, lz = (np.asarray(a, float) for a in (lx, ly, lz))
    groups = _groups(ports, lx, ly)
    room = len(ports) * 2 <= MAX_PORT_ENTRIES
    cells = {p.number: min(uniform_cells(p, mat, lx, ly, lz),
                           _cells_to_next_feed(p, ports, lx, ly))
             for p in ports}
    out = []
    for p in ports:
        axis, sign, i = _feed(p, lx, ly)
        line = lx if axis == 0 else ly
        h = abs(p.z_hi_mm - p.z_lo_mm)
        n = min(cells[q] for q in groups[p.number])
        x = np.abs(line[i + sign * np.arange(n + 1)] - line[i])
        avail = float(x[-1])
        last = avail - min(END_H * h, 0.35 * avail)
        d2 = min(D2_H * h, last)
        p2 = int(np.argmin(np.abs(x - d2)))
        p1 = min(int(np.argmin(np.abs(x - d2 * D1_H / D2_H))), p2 - 1)
        if p2 - p1 < 2 and p2 + 1 <= n and x[p2 + 1] <= last:
            p2 += 1                         # coarse cells: widen
        if not room or p1 <= NEAR:
            p1, p2 = NEAR, 0
        pl = PortPlane(p.number, p1, p2, round(avail, 4), round(h, 4),
                       groups[p.number])
        # I is sampled half a cell toward +axis from the V node
        def node(c):
            return abs(line[i + sign * c] - line[i])

        def mid(c):
            a = i + sign * c
            return sign * (0.5 * (line[a] + line[a + 1]) - line[i])
        pl.d_mm = tuple(float(node(c)) for c in (NEAR, p1, p2 or p1))
        pl.h_mm = tuple(float(mid(c)) for c in (p1, p2 or p1))
        out.append(pl)
    return out


def plan_probes(probes, mat, lx, ly, lz):
    """[PortPlane] for line probes: the first plane NEAR cells on from
    the probe, where uniform_cells starts comparing, the second at least
    1.5 board heights and two cells further, inside the uniform part.
    p2 = 0 where the line is not uniform that far. Put probes well clear
    of vias: 0.7 mm from bridge3090's unstitched through vias the pair
    read eps_eff 4.69 in a 4.5 dielectric and Zdiff 7 % low."""
    lx, ly = np.asarray(lx, float), np.asarray(ly, float)
    groups = _groups(probes, lx, ly)
    cells = {p.number: uniform_cells(p, mat, lx, ly, np.asarray(lz, float))
             for p in probes}
    out = []
    for p in probes:
        axis, sign, i = _feed(p, lx, ly)
        line = lx if axis == 0 else ly
        h = abs(p.z_hi_mm - p.z_lo_mm)
        n = min(cells[q] for q in groups[p.number])
        x = np.abs(line[i + sign * np.arange(max(n, NEAR) + 1)] - line[i])
        far = [c for c in range(NEAR + 2, n + 1)
               if x[c] - x[NEAR] >= (D2_H - D1_H) * h]
        p2 = far[0] if far else 0

        def mid(c):
            a = i + sign * c
            return sign * (0.5 * (line[a] + line[a + 1]) - line[i])
        out.append(PortPlane(p.number, NEAR, p2, round(float(x[-1]), 4),
                             round(h, 4), groups[p.number],
                             d_mm=(0.0, float(x[NEAR]), float(x[p2])),
                             h_mm=(float(mid(NEAR)), float(mid(p2)))))
    return out


def with_planes(ports, planes):
    """GpuPorts measuring at p1, plus a passive probe entry at p2."""
    by = {pl.number: pl for pl in planes}
    first = [replace(p, plane_cells=by[p.number].p1) for p in ports]
    second = [replace(p, number=PROBE + p.number, probe=True,
                      plane_cells=by[p.number].p2)
              for p in ports if by[p.number].p2]
    return first + second


def _step(lmat, cmat, w, d):
    """Chain matrix of a lossless (or complex-C) line group over d:
    [V; I] upstream = _step @ [V; I] downstream. (nf, 2n, 2n)."""
    n = lmat.shape[0]
    g = np.zeros((len(w), 2 * n, 2 * n), complex)
    g[:, :n, n:] = 1j * w[:, None, None] * lmat
    g[:, n:, :n] = 1j * w[:, None, None] * cmat
    g = g * d
    out = np.broadcast_to(np.eye(2 * n, dtype=complex), g.shape).copy()
    term = out
    for k in range(1, 25):                  # short lines: |g| < ~3
        term = term @ g / k
        out = out + term
    return out


def _fit_lc(x1, x2, i1, i2, w, d1, d2, h1, h2):
    """(L, C) per mm of a group from V at d1 < d2 and I at h1, h2;
    arrays (nf, n, n_excitations)."""
    n = x1.shape[1]
    dd = d2 - d1
    wt = w[:, None, None]

    def regress(dy, sy):
        # dy = jw K sy, K real-ish and constant over the band; every
        # excitation and frequency weighs by its own signal
        a = np.moveaxis(1j * wt * sy, 1, 2).reshape(-1, n)
        b = np.moveaxis(dy, 1, 2).reshape(-1, n)
        k = np.linalg.lstsq(a, b, rcond=None)[0].T
        return 0.5 * (k + k.T)              # reciprocal by definition

    # first pass: I taken at the V planes, tanh(x) = x
    lm = regress(x1 - x2, (i1 + i2) * dd / 2)
    cm = regress(i1 - i2, (x1 + x2) * dd / 2)
    for _ in range(6):
        # I moved onto the V planes with the current constants
        j1 = i1 + 1j * wt * (h1 - d1) * (cm @ x1)
        j2 = i2 + 1j * wt * (h2 - d2) * (cm @ x2)
        # tanh(g) = g (1 - g^2 / 3): g^2 is LC and CL on the diagonal
        q = -(w * dd / 2)[:, None, None] ** 2 / 3.0
        sv, si = x1 + x2, j1 + j2
        lm = regress(x1 - x2, (si - q * (cm @ lm @ si)) * dd / 2)
        cm = regress(j1 - j2, (sv - q * (lm @ cm @ sv)) * dd / 2)
    return lm, cm


def _grab(results, key, group, off=0):
    """(nf, len(group), excitations) of one port quantity."""
    return np.stack([np.stack([r["ports"][off + n][key] for r in results],
                              -1) for n in group], 1)


def _fit_group(results, pl, w, half_step, band):
    """V, I at a group's first planes and the group's (L, C) per mm from
    its two planes."""
    grp = pl.group
    v1 = _grab(results, "V", grp)
    c1 = _grab(results, "I", grp) * half_step
    v2 = _grab(results, "V", grp, PROBE)
    c2 = _grab(results, "I", grp, PROBE) * half_step
    (_dr, d1, d2), (h1, h2) = pl.d_mm, pl.h_mm
    lm, cm = _fit_lc(v1[band], v2[band], c1[band], c2[band],
                     w[band], d1, d2, h1, h2)
    return v1, c1, lm, cm


def _line_info(by, grp, lm, cm):
    """Per port of a group: the planes used and the line they measured."""
    z0 = np.sqrt(np.diag(lm).real / np.diag(cm).real) * 376.730313668
    eeff = np.diag(lm @ cm).real * 299.792458e9 ** 2
    zdiff = None
    if len(grp) == 2:
        # odd mode of the two lines: L11 - L12 over C11 - C12
        lo = (lm[0, 0] + lm[1, 1] - lm[0, 1] - lm[1, 0]).real / 2
        co = (cm[0, 0] + cm[1, 1] - cm[0, 1] - cm[1, 0]).real / 2
        zdiff = round(2 * float(np.sqrt(lo / co)) * 376.730313668, 2)
    info = {}
    for q, m in enumerate(grp):
        info[m] = {"plane_mm": round(by[m].d_mm[1], 3),
                   "plane2_mm": round(by[m].d_mm[2], 3),
                   "plane_heights": round(by[m].d_mm[1]
                                          / by[m].height_mm, 2),
                   "uniform_mm": by[m].uniform_mm, "moved": True,
                   "line_z0_ohm": round(float(z0[q]), 2),
                   "line_eps_eff": round(float(eeff[q]), 3),
                   "coupled_with": [x for x in grp if x != m]}
        if zdiff is not None:
            info[m]["pair_zdiff_ohm"] = zdiff
    return info


def line_constants(results, planes, dt_s, fit_band_hz):
    """{number: line} from probes alone (with_planes of probe GpuPorts):
    Z0, eps_eff and, for two lines side by side, Zdiff of the line the
    planes sit on. Planes with no second plane are left out."""
    freq = np.asarray(results[0]["freq_hz"], float)
    w = 2 * np.pi * freq
    half_step = np.exp(0.5j * w * dt_s)[:, None, None]
    band = (freq >= fit_band_hz[0]) & (freq <= fit_band_hz[1])
    by = {pl.number: pl for pl in planes}
    info, done = {}, set()
    for pl in planes:
        if pl.number in done or not pl.p2 or any(
                not by[m].p2 for m in pl.group):
            continue
        done.update(pl.group)
        _v, _c, lm, cm = _fit_group(results, pl, w, half_step, band)
        info.update(_line_info(by, pl.group, lm, cm))
    return info


def s_matrix_at_ports(results, planes, dt_s, fit_band_hz):
    """(freq, S, info) from solves of with_planes(...) ports: waves
    measured at the far planes, S = B A^-1 referred to the plane NEAR
    cells from each feed. info: per port the planes used and the line
    constants they gave."""
    freq = np.asarray(results[0]["freq_hz"], float)
    w = 2 * np.pi * freq
    half_step = np.exp(0.5j * w * dt_s)[:, None, None]   # H lags E
    by = {pl.number: pl for pl in planes}
    nums = [pl.number for pl in planes]
    pos = {n: q for q, n in enumerate(nums)}
    ne = len(results)
    v0 = np.zeros((len(freq), len(nums), ne), complex)
    i0 = np.zeros_like(v0)

    band = (freq >= fit_band_hz[0]) & (freq <= fit_band_hz[1])
    info, done = {}, set()
    for n in nums:
        pl = by[n]
        if n in done:
            continue
        grp = pl.group if pl.p2 else (n,)
        done.update(grp)
        rows = [pos[m] for m in grp]
        if not pl.p2:
            v0[:, rows] = _grab(results, "V", grp)
            i0[:, rows] = _grab(results, "I", grp) * half_step
            info[n] = {"plane_mm": round(pl.d_mm[1], 3),
                       "plane_heights": round(pl.d_mm[1]
                                              / pl.height_mm, 2),
                       "uniform_mm": pl.uniform_mm, "moved": False}
            continue
        v1, c1, lm, cm = _fit_group(results, pl, w, half_step, band)
        (dr, d1, _d2), (h1, _h2) = pl.d_mm, pl.h_mm
        j1 = c1 + 1j * w[:, None, None] * (h1 - d1) * (cm @ v1)
        back = _step(lm, cm, w, d1 - dr) @ np.concatenate([v1, j1], 1)
        v0[:, rows], i0[:, rows] = back[:, :len(grp)], back[:, len(grp):]
        info.update(_line_info(by, grp, lm, cm))
    r = np.array([results[0]["ports"][n]["r_ohm"]
                  for n in nums])[None, :, None] / 376.730313668
    a = (v0 + i0 * r) / (2 * np.sqrt(r))
    b = (v0 - i0 * r) / (2 * np.sqrt(r))
    s = np.einsum("fij,fjk->fik", b, np.linalg.inv(a))
    return freq, s, info
