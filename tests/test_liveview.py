# SPDX-License-Identifier: Apache-2.0
"""P1.5 V2 live-render smoke (fps gate lives in gen_p15_live on the 3090)."""
import numpy as np
import pytest

from pyff.ffdtd import FF3D, FfdtdUnavailable, load_lib

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module", autouse=True)
def cuda():
    try:
        load_lib()
    except FfdtdUnavailable as e:
        pytest.skip(str(e))


def test_render_frame_smoke():
    from pyff.liveview import LiveView
    sim = FF3D(64, 48, 32)
    sim.set_dt(0.5)
    mat = np.zeros((32, 48, 64), np.uint8)
    mat[10, 20:28, :] = 2
    sim.set_materials(mat.ravel(), np.array([1.0, -1.0, -1.0], np.float32))
    wave = (np.sin(np.arange(200) / 7.0) *
            np.hanning(200)).astype(np.float32)
    sim.step(200, src=(FF3D.EZ, 32, 24, 8, wave))
    lv = LiveView(sim, w=320, h=240, pec_id=2)
    img = lv.frame(emax=float(np.abs(sim.read(2)).max()) or 1.0)
    assert img.shape == (240, 320, 4)
    assert img[:, :, 3].min() == 255
    assert img[:, :, :3].std() > 1.0        # not a blank frame
    # camera orbit changes the image
    img2 = lv.frame(azim=120.0, emax=0.1)
    assert not np.array_equal(img, img2)
    lv.close()
    sim.close()
