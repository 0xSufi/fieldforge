# SPDX-License-Identifier: Apache-2.0
"""P1.2 port-site walker unit tests (synthetic track chains, no KiCad)."""
import pytest

from pyff.extract import _Seg, walk_to_port_site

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
