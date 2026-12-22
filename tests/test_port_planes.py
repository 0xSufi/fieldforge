# SPDX-License-Identifier: Apache-2.0
"""pyff.port_planes: where the GPU FDTD ports measure and how the
result is carried back to the reference plane. CPU only - the waves
are made from line theory, so the right answer is known; the solver
side is gated by validation/gen_p43_port_planes.py and the gpu tier."""
import numpy as np
import pytest

from pyff import port_planes as pp
from pyff.ffdtd_solver import GpuPort

ETA0 = 376.730313668
C_MM = 299.792458e9
F = np.linspace(0.1e9, 6e9, 60)
BAND = (1.2e9, 6e9)
LEN = 30.0


def line_constants(coupled):
    """(L, C) per mm, normalized to eta0: 50 ohm, eps_eff 3.4; a pair
    adds 15 % inductive and 9 % capacitive coupling."""
    z0, v = 50.0 / ETA0, C_MM / np.sqrt(3.4)
    lm, cm = np.array([[z0 / v]]), np.array([[1.0 / (z0 * v)]])
    if coupled:
        lm = lm[0, 0] * np.array([[1.0, 0.15], [0.15, 1.0]])
        cm = cm[0, 0] * np.array([[1.0, -0.09], [-0.09, 1.0]])
    return lm, cm


def state(lm, cm, w, d, v0, i0):
    """(V, I toward +x) at x = d from the state at x = 0."""
    n = len(lm)
    x = pp._step(lm, cm, np.array([w]), -d)[0] @ np.concatenate([v0, i0])
    return x[:n], x[n:]


def synthetic(coupled, dt_s=1e-13):
    """Solver-shaped results for a uniform line (or pair) between
    terminations at x = 0 and x = LEN, plus planes and the exact S at
    the reference planes."""
    lm, cm = line_constants(coupled)
    n = len(lm)
    r = 50.0 / ETA0
    # ports 1..n at x = 0 looking +x, n+1..2n at x = LEN looking -x
    dr, d1, d2, dh = 0.3, 4.0, 6.4, 0.2
    planes = []
    for q in range(2 * n):
        near = q < n
        grp = tuple(range(1, n + 1)) if near \
            else tuple(range(n + 1, 2 * n + 1))
        s = 1 if near else -1
        planes.append(pp.PortPlane(q + 1, 9, 12, LEN, 1.6, grp,
                                   (dr, d1, d2),
                                   (d1 + s * dh, d2 + s * dh)))
    res = [{"freq_hz": F, "ports": {
        k: {"V": np.zeros(len(F), complex), "I": np.zeros(len(F), complex),
            "r_ohm": 50.0}
        for q in range(2 * n) for k in (q + 1, pp.PROBE + q + 1)}}
        for _ in range(2 * n)]
    exact = np.zeros((len(F), 2 * n, 2 * n), complex)
    for m, f in enumerate(F):
        w = 2 * np.pi * f
        full = pp._step(lm, cm, np.array([w]), -LEN)[0]
        a, b, c, d = full[:n, :n], full[:n, n:], full[n:, :n], full[n:, n:]
        vs, is_ = [], []
        for e in range(2 * n):
            # source 2 V behind r at port e, r elsewhere
            src = np.zeros(2 * n)
            src[e] = 2.0
            # V0 = s0 - r I0 ; V(L) = s1 + r I(L)
            i0 = np.linalg.solve(
                (b - a * r) - r * (d - c * r),
                src[n:] - (a - r * c) @ src[:n])
            v0 = src[:n] - r * i0
            half = np.exp(-0.5j * w * dt_s)
            for q in range(2 * n):
                pl, row = planes[q], q % n
                s = 1 if q < n else -1
                for key, dv, di in ((q + 1, pl.d_mm[1], pl.h_mm[0]),
                                    (pp.PROBE + q + 1, pl.d_mm[2],
                                     pl.h_mm[1])):
                    xv = dv if s > 0 else LEN - dv
                    xi = di if s > 0 else LEN - di
                    p = res[e]["ports"][key]
                    p["V"][m] = state(lm, cm, w, xv, v0, i0)[0][row]
                    p["I"][m] = s * state(lm, cm, w, xi, v0, i0)[1][row] \
                        * half
            lo = state(lm, cm, w, dr, v0, i0)
            hi = state(lm, cm, w, LEN - dr, v0, i0)
            vs.append(np.concatenate([lo[0], hi[0]]))
            is_.append(np.concatenate([lo[1], -hi[1]]))
        v, i = np.array(vs).T, np.array(is_).T
        exact[m] = (v - r * i) @ np.linalg.inv(v + r * i)
    return res, planes, exact, dt_s


@pytest.mark.parametrize("coupled", (False, True))
def test_recovers_exact_s_at_the_reference_plane(coupled):
    res, planes, exact, dt = synthetic(coupled)
    freq, s, info = pp.s_matrix_at_ports(res, planes, dt, BAND)
    b = (freq >= BAND[0]) & (freq <= BAND[1])
    assert np.max(np.abs(s - exact)[b]) < 2e-3
    assert np.max(np.abs(s - np.transpose(s, (0, 2, 1)))[b]) < 1e-3
    assert all(v["moved"] for v in info.values())
    if not coupled:
        assert info[1]["line_z0_ohm"] == pytest.approx(50.0, abs=0.1)
        assert info[1]["line_eps_eff"] == pytest.approx(3.4, abs=0.01)
        assert "pair_zdiff_ohm" not in info[1]
    else:
        assert info[1]["coupled_with"] == [2]
        # 2 * 50 * sqrt((1 - 0.15) / (1 + 0.09))
        assert info[1]["pair_zdiff_ohm"] == pytest.approx(88.31, abs=0.1)


def test_a_pair_treated_as_two_lone_lines_is_wrong():
    """Why ports are grouped."""
    res, planes, exact, dt = synthetic(True)
    for pl in planes:
        pl.group = (pl.number,)
    freq, s, _ = pp.s_matrix_at_ports(res, planes, dt, BAND)
    b = freq >= BAND[0]
    assert np.max(np.abs(s - exact)[b]) > 0.02


# ---------------------------------------------------------------- planning

LX = np.linspace(0.0, 30.0, 151)            # 0.2 mm
LY = np.linspace(-6.0, 6.0, 61)
LZ = np.array([-5, -3, -1.5, -0.5, 0.0, 0.1, 0.4, 0.8, 1.2, 1.5, 1.6,
               1.7, 3.0, 5.0])
PORTS = [GpuPort(1, 5.0, 0.0, 0.0, 1.6, "+x", 2.0),
         GpuPort(2, 25.0, 0.0, 0.0, 1.6, "-x", 2.0)]


def board():
    m = np.zeros((len(LX), len(LY), len(LZ)), np.uint8)
    m[:, :, 5:10] = 1
    m[:, :, 10] = 2                                  # plane
    m[25:125, (LY >= -1) & (LY < 1), 4] = 2          # trace 5..25 mm
    return m


def test_planes_sit_where_the_line_is_uniform():
    a, b = pp.plan(PORTS, board(), LX, LY, LZ)
    assert a.uniform_mm == pytest.approx(19.8, abs=0.21)
    assert a.d_mm[0] == pytest.approx(0.4)
    assert a.d_mm[1] == pytest.approx(2.5 * 1.6, abs=0.11)
    assert a.d_mm[2] == pytest.approx(4.0 * 1.6, abs=0.11)
    # the I sample is half a cell toward +x of its V node
    assert a.h_mm[0] == pytest.approx(a.d_mm[1] + 0.1)
    assert b.h_mm[0] == pytest.approx(b.d_mm[1] - 0.1)


@pytest.mark.parametrize("what", ("width", "plane", "neighbour"))
def test_any_change_of_cross_section_ends_the_uniform_part(what):
    m = board()
    if what == "width":
        m[60:125, (LY >= 1) & (LY < 1.6), 4] = 2
    elif what == "plane":
        m[60:70, :, 10] = 0
    else:
        m[60:125, (LY >= 3) & (LY < 4), 4] = 2
    a, _ = pp.plan(PORTS, m, LX, LY, LZ)
    assert a.uniform_mm == pytest.approx(6.8, abs=0.21)
    assert a.d_mm[2] <= 6.8 - 0.35 * 6.8 + 0.11
    assert a.d_mm[0] < a.d_mm[1] < a.d_mm[2]


def test_the_uniform_part_ends_at_the_next_feed():
    """Copper running on past the other port is not line."""
    m = board()
    m[25:150, (LY >= -1) & (LY < 1), 4] = 2
    near = [PORTS[0], GpuPort(2, 12.0, 0.0, 0.0, 1.6, "-x", 2.0)]
    a, _ = pp.plan(near, m, LX, LY, LZ)
    assert a.uniform_mm == pytest.approx(7.0, abs=0.21)


def test_no_room_keeps_the_near_plane_and_says_so():
    m = board()
    m[28:125, :, 4] = 0                              # 0.6 mm of trace
    a, b = pp.plan(PORTS, m, LX, LY, LZ)
    assert a.p2 == 0 and a.p1 == pp.NEAR
    ports = pp.with_planes(PORTS, [a, b])
    assert [p.number for p in ports][:2] == [1, 2]
    assert pp.PROBE + 1 not in [p.number for p in ports]


def test_pairs_are_grouped_and_lone_ports_are_not():
    def port(n, y, d="+x", x=5.0):
        return GpuPort(n, x, y, 0.0, 1.6, d, 2.0)
    g = pp._groups([port(1, -1.5), port(2, 1.5), port(3, 1.5, "-x", 25.0),
                    port(4, 30.0), port(5, 1.5, "+x", 9.0)], LX, LY)
    assert g[1] == g[2] == (1, 2)
    assert g[3] == (3,) and g[4] == (4,) and g[5] == (5,)


def test_probes_do_not_touch_the_board():
    a = pp.plan(PORTS, board(), LX, LY, LZ)
    ports = pp.with_planes(PORTS, a)
    assert [p.probe for p in ports] == [False, False, True, True]
    assert [p.number for p in ports] == [1, 2, 1001, 1002]
    assert ports[0].plane_cells == a[0].p1
    assert ports[2].plane_cells == a[0].p2


def test_line_probes_start_two_cells_in_and_need_room():
    """Planes start NEAR cells on, where the uniform part is checked
    from; the second 1.5 heights further, or none."""
    probe = GpuPort(101, 10.0, 0.0, 0.0, 1.6, "+x", 2.0, probe=True)
    (a,) = pp.plan_probes([probe], board(), LX, LY, LZ)
    assert a.p1 == pp.NEAR and a.p2 > a.p1 + 1
    assert a.d_mm[1] == pytest.approx(0.4)
    assert a.d_mm[2] - a.d_mm[1] >= 1.5 * 1.6
    assert all(p.probe for p in pp.with_planes([probe], [a]))
    m = board()
    m[60:, :, 4] = 0                         # the trace ends 2 mm on
    (b,) = pp.plan_probes([probe], m, LX, LY, LZ)
    assert b.p2 == 0
