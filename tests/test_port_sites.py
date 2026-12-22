# SPDX-License-Identifier: Apache-2.0
"""P1.2 port-site walker unit tests (synthetic track chains, no KiCad)."""

import math

from pyff.extract import _pads_by_layer, _Seg, _walk, walk_to_port_site

W = 200_000        # 0.2 mm trace
TOL = 1_000


def seg(sx, sy, ex, ey, w=W):
    return _Seg(sx, sy, ex, ey, layer=3, width=w)


class TestWalker:
    def test_long_straight_hosts_port_with_setback(self):
        segs = [seg(0, 0, 5_000_000, 0)]
        site = walk_to_port_site(segs, (0, 0), TOL)
        assert site is not None
        x, y, direction, w, plen, setback = site
        assert direction == "+x"
        assert y == 0
        assert x == int(1.5 * W)          # set back from the endpoint
        assert w == W
        assert plen == 500_000            # 3w = 0.6 mm capped at 0.5 mm

    def test_short_pad_stub_then_straight_walks_one_hop(self):
        segs = [seg(0, 0, 300_000, 0),                 # too short to host
                seg(300_000, 0, 6_000_000, 0)]
        site = walk_to_port_site(segs, (0, 0), TOL)
        assert site is not None
        x, y, direction, *_ = site
        assert direction == "+x"
        assert x == 300_000 + int(1.5 * W)

    def test_oblique_segment_skipped(self):
        segs = [seg(0, 0, 800_000, 800_000),           # 45 degrees
                seg(800_000, 800_000, 800_000, 7_000_000)]
        site = walk_to_port_site(segs, (0, 0), TOL)
        assert site is not None
        x, y, direction, *_ = site
        assert direction == "+y"
        assert x == 800_000
        assert y == 800_000 + int(1.5 * W)

    def test_all_oblique_returns_none(self):
        segs = [seg(0, 0, 700_000, 700_000),
                seg(700_000, 700_000, 1_200_000, 1_400_000)]
        assert walk_to_port_site(segs, (0, 0), TOL) is None

    def test_negative_direction(self):
        segs = [seg(10_000_000, 0, 4_000_000, 0)]
        site = walk_to_port_site(segs, (10_000_000, 0), TOL)
        x, y, direction, *_ = site
        assert direction == "-x"
        assert x == 10_000_000 - int(1.5 * W)

    def test_thin_trace_gets_floored_port_len(self):
        thin = 60_000  # 60 um
        segs = [seg(0, 0, 3_000_000, 0, w=thin)]
        site = walk_to_port_site(segs, (0, 0), TOL)
        *_, plen, _sb = site
        assert plen == 250_000            # floor 0.25 mm, not 3w=0.18

    def test_segment_barely_too_short_walks_on(self):
        # needs plen + 3w = 0.6 + 0.6 = 1.2 mm; give 1.0 mm then straight
        segs = [seg(0, 0, 1_000_000, 0),
                seg(1_000_000, 0, 9_000_000, 0)]
        site = walk_to_port_site(segs, (0, 0), TOL)
        x, *_ = site
        assert x == 1_000_000 + int(1.5 * W)

    def test_arc_made_of_many_segments_is_walked_through(self):
        """A KiCad teardrop or arc is dozens of short tracks; the clean
        run behind it must still be found."""
        n, r = 30, 1_000_000
        pts = [(int(r * math.sin(q * math.pi / 2 / n)),
                int(r * (1 - math.cos(q * math.pi / 2 / n))))
               for q in range(n + 1)]
        segs = [seg(*a, *b) for a, b in zip(pts, pts[1:])]
        segs.append(seg(*pts[-1], pts[-1][0], pts[-1][1] + 5_000_000))
        site = walk_to_port_site(segs, (0, 0), TOL)
        assert site is not None and site[2] == "+y"
        assert abs(site[0] - r) <= 1


def on(layer, sx, sy, ex, ey, w=110_000):
    return _Seg(sx, sy, ex, ey, layer=layer, width=w)


class TestViaInTheWalk:
    """bridge3090 NV12_L0L0, capacitor end: pad, 1.1 mm of track at 1 in
    12 on F.Cu, a via, then 30 mm straight on In2. The strict rule walked
    through the via and set the port 0.4 mm past it, the via and the
    F.Cu track hanging off its feed: the pair read 6 % non-reciprocal."""

    def test_near_axis_track_before_a_via_hosts_the_port(self):
        segs = [on(0, 0, 0, 92_000, 1_125_000),            # 1 in 12
                on(1, 92_000, 1_125_000, 92_000, 31_000_000)]
        (x, y, direction, *_), host, walked = _walk(segs, (0, 0), TOL)
        assert host.layer == 0 and walked == 0
        assert direction == "+y"
        assert (x, y) == (0, int(1.5 * 110_000))

    def test_steep_track_before_a_via_still_walks_through(self):
        segs = [on(0, 0, 0, 600_000, 1_000_000),           # 31 degrees
                on(1, 600_000, 1_000_000, 600_000, 31_000_000)]
        (x, y, direction, *_), host, _w = _walk(segs, (0, 0), TOL)
        assert host.layer == 1 and direction == "+y"
        assert x == 600_000

    def test_straight_run_on_the_same_layer_beats_a_near_axis_one(self):
        segs = [on(0, 0, 0, 92_000, 1_125_000),
                on(0, 92_000, 1_125_000, 92_000, 9_000_000)]
        (x, y, *_), host, _w = _walk(segs, (0, 0), TOL)
        assert host is segs[1]
        assert y == 1_125_000 + int(1.5 * 110_000)


class _Id:
    def __init__(self, v):
        self.value = v


class _Pad:
    def __init__(self, name, layers):
        self.id = _Id(name)
        self.padstack = type("S", (), {"layers": layers})()


class TestPadsByLayer:
    """KiCad gives a pad's shape on any layer asked; only the layers it
    is on may be drawn."""
    F, B = 3, 34
    PADS = [_Pad("top", [3, 42]), _Pad("bottom", [34, 41]),
            _Pad("through", [3, 34])]
    WANT = {3: ["top", "through"], 34: ["bottom", "through"]}

    def _names(self, board):
        got = _pads_by_layer(board, self.PADS, {3: "F.Cu", 34: "B.Cu"})
        return {k: [p.id.value for p in v] for k, v in got.items()}

    def test_uses_kicads_presence_check(self):
        class Board:
            def check_padstack_presence_on_layers(self, pads, layers):
                return {p: {lid: lid in p.padstack.layers
                            for lid in layers} for p in pads}
        assert self._names(Board()) == self.WANT

    def test_falls_back_to_the_padstack_on_older_kicad(self):
        class Old:
            pass

        class Refuses:
            def check_padstack_presence_on_layers(self, pads, layers):
                raise RuntimeError("no handler")
        assert self._names(Old()) == self.WANT
        assert self._names(Refuses()) == self.WANT


class TestRawSiteDirection:
    """HackRF marzipan / neapolitan / LNA915: tracks end in a jog onto
    the pad, and the port left at that end pointed along the jog."""

    def _dir(self, segs, at, into, w=W):
        from pyff.extract import raw_site_direction
        return raw_site_direction(segs, at, into, w, TOL)

    def test_jog_at_the_end_does_not_set_the_direction(self):
        # 36 um diagonal jog, then 2 mm down
        segs = [seg(0, 0, 25_000, -25_000),
                seg(25_000, -25_000, 25_000, -2_000_000)]
        assert self._dir(segs, (0, 0), (25_000, -25_000)) == "-y"
        # from the other end the long segment itself decides
        assert self._dir(segs, (25_000, -2_000_000), (0, 1)) == "+y"

    def test_looks_three_widths_in_not_further(self):
        # 0.7 mm along x (3 w = 0.6), then a long run along y
        segs = [seg(0, 0, 700_000, 0), seg(700_000, 0, 700_000, 9_000_000)]
        assert self._dir(segs, (0, 0), (1, 0)) == "+x"

    def test_lone_endpoint_keeps_its_segment_direction(self):
        assert self._dir([], (0, 0), (0, -5)) == "-y"


class TestSlideStaysOnTheTrace:
    def test_port_on_a_diagonal_is_not_slid_off_it(self):
        """StickHub P2: 0.9 mm beside the copper after 'refinement'."""
        from shapely.geometry import LineString, Point, Polygon as Shp

        from pyff.extract import ExtractionReport, refine_port_sites
        from pyff.model import (CopperLayerGeometry, LayerRole, Polygon,
                                PortSpec, Stackup, StackupLayer)
        mm = 1_000_000
        st = Stackup(layers=(
            StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=3),
            StackupLayer("c", LayerRole.DIELECTRIC_CORE, mm, epsilon_r=4.3),
            StackupLayer("B.Cu", LayerRole.COPPER, 35_000,
                         kicad_layer=34)))

        def poly(shape):
            return Polygon(outline=tuple(
                (int(x), int(y)) for x, y in shape.exterior.coords[:-1]))
        trace = LineString([(0, 0), (-3 * mm, -3 * mm)]).buffer(75_000)
        # no plane at the trace end: the old code went looking for it
        plane = Shp([(-9 * mm, -9 * mm), (-0.5 * mm, -9 * mm),
                     (-0.5 * mm, 9 * mm), (-9 * mm, 9 * mm)])
        port = PortSpec("P1", 0, 0, "F.Cu", "S", direction="-x",
                        width_nm=150_000, site_kind="raw")
        rep = ExtractionReport()
        res = refine_port_sites(
            [port], (CopperLayerGeometry("F.Cu", (poly(trace),), net="S"),
                     CopperLayerGeometry("B.Cu", (poly(plane),),
                                         net="GND")), st, rep)
        out = (res[0] if isinstance(res, tuple) else res)[0]
        assert trace.buffer(1).contains(Point(out.x_nm, out.y_nm))
        assert any("unreliable" in w for w in rep.warnings)


class TestPortsHaveAReturn:
    """StickHub /U1D+-: one port referred to bare board, one to the other
    signal of the pair crossing underneath; an hour of solving gave
    S41 = -116 dB against S14 = -57 dB."""
    MM = 1_000_000

    def _board(self, *back):
        """20 mm trace S on F.Cu; back = (net, x0, x1, y0, y1) in mm."""
        from pyff.model import (BoardGeometry, CopperLayerGeometry,
                                LayerRole, Polygon, PortSpec, Stackup,
                                StackupLayer)
        mm = self.MM
        st = Stackup(layers=(
            StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=3),
            StackupLayer("c", LayerRole.DIELECTRIC_CORE, mm, epsilon_r=4.3),
            StackupLayer("B.Cu", LayerRole.COPPER, 35_000,
                         kicad_layer=34)))

        def rect(x0, x1, y0, y1):
            return Polygon(outline=tuple(
                (int(x * mm), int(y * mm)) for x, y in
                ((x0, y0), (x1, y0), (x1, y1), (x0, y1))))
        copper = [CopperLayerGeometry("F.Cu", (rect(0, 20, -.1, .1),),
                                      net="S")]
        copper += [CopperLayerGeometry("B.Cu", (rect(*r),), net=n)
                   for n, *r in back]
        ports = tuple(PortSpec(
            f"P{q}", int(x * mm), 0, "F.Cu", "S", direction=d,
            width_nm=200_000, site_kind="trace_end")
            for q, (x, d) in enumerate(((1, "+x"), (19, "-x")), 1))
        return BoardGeometry(source="t", stackup=st,
                             copper=tuple(copper), vias=(),
                             ports=ports)

    def _check(self, g, nets):
        from pyff.board_sim import ports_from_geometry, require_port_returns
        require_port_returns(g, ports_from_geometry(g, nets=["S"]), nets)

    def test_plane_under_both_ports_passes(self):
        self._check(self._board(("GND", -5, 25, -5, 5)), ["S"])

    def test_bare_board_under_a_port_is_refused_by_name(self):
        import pytest
        with pytest.raises(ValueError, match="port 2 .*no copper") as e:
            self._check(self._board(("GND", -5, 10, -5, 5)), ["S"])
        assert "port 1 at" not in str(e.value)

    def test_the_other_simulated_net_is_not_a_return(self):
        import pytest
        g = self._board(("GND", -5, 10, -5, 5), ("T", 15, 25, -5, 5))
        self._check(g, ["S"])               # T is a plane to S alone
        with pytest.raises(ValueError, match="simulated net T"):
            self._check(g, ["S", "T"])

    def test_gpu_route_refuses_before_solving(self, tmp_path):
        import pytest

        from pyff.run_board_ffdtd import solve_geometry_ffdtd
        with pytest.raises(ValueError, match="no return path"):
            solve_geometry_ffdtd(self._board(("GND", -5, 10, -5, 5)), ["S"],
                                 tmp_path, 6e9, "x", progress=lambda m: None)

    def test_site_finder_wants_a_plane_not_a_crossing_trace(self):
        from pyff.extract import ExtractionReport, refine_port_sites

        def ref(*back):
            g, rep = self._board(*back), ExtractionReport()
            out, _copper = refine_port_sites(
                list(g.ports), g.copper, g.stackup, rep)
            return out[0].ref_layer, rep.warnings
        assert ref(("GND", -5, 25, -5, 5))[0] == "B.Cu"
        for back in (("T", -5, 25, -.1, .1), ("S", -5, 25, -5, 5)):
            got, warnings = ref(back)
            assert got is None
            assert any("no site with reference" in w for w in warnings)

    def test_a_plane_net_gets_one_warning_not_one_per_stub(self):
        from dataclasses import replace

        from pyff.extract import ExtractionReport, refine_port_sites
        g, rep = self._board(("S", -5, 25, -5, 5)), ExtractionReport()
        many = [replace(g.ports[0], name=f"P{q}", x_nm=(1 + q) * self.MM)
                for q in range(12)]
        refine_port_sites(many, g.copper, g.stackup, rep)
        assert len(rep.warnings) == 1 and "12 port sites" in rep.warnings[0]

    def test_a_via_clearance_beside_the_port_does_not_move_it(self):
        from dataclasses import replace

        from pyff.extract import ExtractionReport, refine_port_sites
        from pyff.model import Polygon
        g = self._board(("GND", -5, 25, -5, 5))
        mm = self.MM
        hole = tuple((int(x * mm), int(y * mm)) for x, y in
                     ((1.1, .2), (1.3, .2), (1.3, .5), (1.1, .5)))
        back = g.copper[1]
        back = replace(back, polygons=(
            Polygon(back.polygons[0].outline, (hole,)),))
        out, _copper = refine_port_sites(
            list(g.ports), (g.copper[0], back), g.stackup,
            ExtractionReport())
        assert (out[0].x_nm, out[0].ref_layer) == (g.ports[0].x_nm, "B.Cu")

    def _with_pad(self, x1):
        """The board with a 1 mm wide pad of the net from x = 0 to x1."""
        from dataclasses import replace

        from pyff.extract import ExtractionReport, refine_port_sites
        from pyff.model import CopperLayerGeometry, Polygon
        g = self._board(("GND", -5, 25, -5, 5))
        mm = self.MM
        pad = Polygon(outline=tuple(
            (int(x * mm), int(y * mm)) for x, y in
            ((0, -.5), (x1, -.5), (x1, .5), (0, .5))))
        copper = (replace(g.copper[0],
                          polygons=g.copper[0].polygons + (pad,)),
                  g.copper[1])
        assert isinstance(copper[0], CopperLayerGeometry)
        out, _copper = refine_port_sites(list(g.ports), copper, g.stackup,
                                         ExtractionReport())
        return [(p.x_nm / mm, p.ref_layer) for p in out]

    def test_a_port_on_its_own_pad_moves_onto_the_track(self):
        """bridge3090 NV12 pair: ports on 0.5 mm capacitor pads read
        |S21| 1.11 one way and 0.71 the other. The site is the first
        one whose footprint has a track width of bare board to each
        side: 1.5 mm, a width past the pad's end at 1.3 mm."""
        import pytest
        got = self._with_pad(1.3)
        assert got[0] == (pytest.approx(1.6), "B.Cu")
        assert got[1] == (19.0, "B.Cu")          # the other end: no pad

    def test_a_pad_longer_than_the_slide_keeps_the_first_site(self):
        assert self._with_pad(4.0)[0] == (1.0, "B.Cu")

    def test_off_the_pad_along_a_track_a_few_degrees_off_the_axis(self):
        """bridge3090 NV12 capacitor end: the 0.11 mm track leaves the
        pad's centre at 1 in 12, so by the pad's end it is 0.7 of a width
        off the slide's axis and no site along it was on the track."""
        from shapely.geometry import LineString, box

        from pyff.extract import ExtractionReport, refine_port_sites
        from pyff.model import (CopperLayerGeometry, Polygon, PortSpec)
        g = self._board(("GND", -5, 25, -5, 5))
        mm, w = self.MM, 110_000

        def poly(shape):
            return Polygon(outline=tuple(
                (int(x), int(y)) for x, y in shape.exterior.coords[:-1]))
        pad = box(0, -0.175 * mm, 1.4 * mm, 0.175 * mm)
        track = LineString([(0.7 * mm, 0), (2.52 * mm, 0.152 * mm)]).buffer(
            w / 2, cap_style=2)
        port = PortSpec("P1", int(0.7 * mm + 1.5 * w), 0, "F.Cu", "S",
                        direction="+x", width_nm=w, site_kind="trace_end")
        rep = ExtractionReport()
        out, _copper = refine_port_sites(
            [port], (CopperLayerGeometry("F.Cu", (poly(pad), poly(track)),
                                         net="S"), g.copper[1]),
            g.stackup, rep)
        p = out[0]
        assert p.ref_layer == "B.Cu" and not rep.warnings
        assert p.x_nm >= 1.4 * mm                   # off the pad
        mid = p.x_nm + 0.33 * mm / 2                # footprint middle
        centre = 0.152 * (mid - 0.7 * mm) / 1.82
        assert abs(p.y_nm - centre) < 0.1 * w
