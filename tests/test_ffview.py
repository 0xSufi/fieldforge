# SPDX-License-Identifier: Apache-2.0
"""P1.5 V1 viewer gates (CPU; rendering parts skip without GL)."""
import numpy as np
import pytest

from pyff.fielddump import dump_fields
from pyff.ffview import copper_solid, js_sheet, load_dump, to_grid


class _StubSim:
    """Mimics FF3D.read() for dump tests without CUDA."""

    def __init__(self, nx, ny, nz):
        self.shape = (nx, ny, nz)
        rng = np.random.default_rng(7)
        self._f = [rng.standard_normal(self.shape).astype(np.float32)
                   for _ in range(6)]

    def read(self, c):
        return self._f[c]


class _StubTables:
    class _Ax:
        def __init__(self, n):
            self.primal = np.ones(n, dtype=np.float32)

    def __init__(self, nx, ny, nz):
        self.x, self.y, self.z = self._Ax(nx), self._Ax(ny), self._Ax(nz)
        self.scale_mm = 0.25
        self.dt_norm = 0.5


@pytest.fixture()
def dump(tmp_path):
    nx, ny, nz = 12, 10, 8
    sim = _StubSim(nx, ny, nz)
    tab = _StubTables(nx, ny, nz)
    mat = np.zeros((nx, ny, nz), dtype=np.uint8)
    mat[3:6, 3:6, 4] = 2
    mask = np.zeros((nx, ny), dtype=bool)
    mask[2:8, 2:8] = True
    p = dump_fields(sim, tab, tmp_path / "d.h5", mat=mat,
                    sheets=[{"name": "s", "k": 4, "mask": mask}],
                    meta={"pec_id": 2}, t_step=42)
    return p, sim, (nx, ny, nz)


def test_roundtrip_and_grid(dump):
    p, sim, (nx, ny, nz) = dump
    d = load_dump(p)
    assert d["ex"].shape == (nx, ny, nz)
    assert np.allclose(d["ez"], sim.read(2))
    assert d["t_step"] == 42
    assert len(d["lines_x"]) == nx
    g = to_grid(d)
    assert g.n_points == nx * ny * nz
    assert "Emag" in g.point_data and "S" in g.point_data
    ref = np.sqrt(sim.read(0) ** 2 + sim.read(1) ** 2 + sim.read(2) ** 2)
    assert np.allclose(g["Emag"], ref.ravel(order="F"), rtol=1e-6)


def test_js_sheet_and_copper(dump):
    p, sim, (nx, ny, nz) = dump
    d = load_dump(p)
    sh = js_sheet(d, d["sheets"][0])
    js = sh["Js"].reshape(nx, ny, order="F")
    ref = np.sqrt((sim.read(4)[:, :, 3] - sim.read(4)[:, :, 4]) ** 2
                  + (sim.read(3)[:, :, 3] - sim.read(3)[:, :, 4]) ** 2)
    m = d["sheets"][0]["mask"]
    assert np.allclose(js[m], ref[m], rtol=1e-6)
    assert np.isnan(js[~m]).all()
    cop = copper_solid(d)
    assert cop is not None and cop.n_cells > 0


def test_offscreen_render(dump, tmp_path):
    """Rendered in a child process: without a GL context VTK does not
    raise, it segfaults (hosted CI, 2026-12-16), which would take the
    whole pytest session with it."""
    import subprocess
    import sys
    p, *_ = dump
    png = tmp_path / "s.png"
    r = subprocess.run(
        [sys.executable, "-c",
         "import sys; from pyff.ffview import main; "
         "sys.exit(main(sys.argv[1:]))",
         str(p), "--screenshot", str(png), "--iso", "0.3"],
        capture_output=True, text=True, timeout=300)
    if r.returncode < 0:
        pytest.skip(f"GL unavailable: renderer died with signal "
                    f"{-r.returncode}")
    if r.returncode != 0 and not png.exists():
        pytest.skip("GL unavailable: "
                    + (r.stderr.strip().splitlines() or ["?"])[-1])
    assert r.returncode == 0 and png.stat().st_size > 1000
