# SPDX-License-Identifier: Apache-2.0
"""Pure-python gates for the ffdtd grid-table builder (no CUDA needed)."""
import numpy as np
import pytest

from pyff.ffdtd_driver import grid_tables_from_lines


class TestGridTables:
    def test_normalization_min_cell_is_one(self):
        t = grid_tables_from_lines([0, 0.2, 1.0, 3.0], [0, 0.5, 1.0],
                                   [0, 0.4, 0.8, 1.2])
        assert t.scale_mm == pytest.approx(0.2)
        assert float(np.min(t.x.primal[:-1])) == pytest.approx(1.0)

    def test_dual_is_average_of_neighbors(self):
        t = grid_tables_from_lines([0, 1, 3, 6], [0, 1, 2], [0, 1, 2])
        # primal cells: 1,2,3 -> dual at interior nodes: 1.5, 2.5
        assert t.x.dual[1] == pytest.approx(1.5)
        assert t.x.dual[2] == pytest.approx(2.5)

    def test_dt_respects_graded_cfl(self):
        t = grid_tables_from_lines([0, 0.1, 10], [0, 0.1, 10], [0, 0.1, 10],
                                   courant=0.9)
        # min normalized cell = 1 per axis -> bound = 0.9/sqrt(3)
        assert t.dt_norm == pytest.approx(0.9 / np.sqrt(3))

    def test_dt_seconds_scales_with_physical_size(self):
        t1 = grid_tables_from_lines([0, 1, 2], [0, 1, 2], [0, 1, 2])
        t2 = grid_tables_from_lines([0, 2, 4], [0, 2, 4], [0, 2, 4])
        assert t2.dt_seconds == pytest.approx(2 * t1.dt_seconds)

    def test_monotonic_lines_required_implicitly(self):
        with pytest.raises(Exception):
            grid_tables_from_lines([0, -1, 2], [0, 1], [0, 1])


class TestSliceGridTables:
    """A rank's slab keeps the units of the whole grid."""
    FINE = np.concatenate([np.arange(0, 1.0, 0.035),
                           np.arange(1.0, 12.0, 0.5)])
    XY = np.arange(0, 10.0, 0.2)

    @pytest.mark.parametrize("lo,hi", ((0, 35), (33, None)))
    def test_slab_matches_the_whole_grid(self, lo, hi):
        from pyff.ffdtd_driver import slice_grid_tables
        lines = [self.XY, self.XY, self.FINE]
        hi = len(self.FINE) if hi is None else hi
        whole = grid_tables_from_lines(*lines)
        part = slice_grid_tables(lines, 2, lo, hi)
        assert part.scale_mm == whole.scale_mm
        assert part.dt_norm == whole.dt_norm
        # cells inside the slab are the whole grid's cells
        assert np.allclose(part.z.primal[:-1],
                           whole.z.primal[lo:hi - 1])
        assert np.allclose(part.z.dual[1:-1], whole.z.dual[lo + 1:hi - 1])
        assert np.array_equal(part.x.primal, whole.x.primal)

    def test_the_slab_alone_would_use_another_unit(self):
        own = grid_tables_from_lines(self.XY, self.XY, self.FINE[33:])
        whole = grid_tables_from_lines(self.XY, self.XY, self.FINE)
        assert own.scale_mm > 3 * whole.scale_mm
