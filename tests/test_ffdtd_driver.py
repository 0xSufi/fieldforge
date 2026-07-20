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
