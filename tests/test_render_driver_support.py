"""FXAA and depth peeling are only used where the OpenGL driver draws them.

With Mesa's llvmpipe software renderer, VTK 9.6 returns an all-black frame
when FXAA is on (a blank viewport on PCs without GPU acceleration), and depth
peeling drops every translucent surface.
"""
import os
import unittest
from unittest import mock

import numpy as np

import viewer_harness as h

from rendering import style as rs

FEATURES = (("fxaa", rs.FXAA_ENV, "_fxaa_test_render", rs.fxaa_supported),
            ("depth_peeling", rs.DEPTH_PEELING_ENV, "_peeling_test_render",
             rs.depth_peeling_supported))


class _CleanCache(unittest.TestCase):
    def setUp(self):
        self._saved = dict(rs._driver_ok)
        rs._driver_ok.clear()

    def tearDown(self):
        rs._driver_ok.clear()
        rs._driver_ok.update(self._saved)


class DriverCheckTest(_CleanCache):
    def test_environment_override_skips_the_driver_test(self):
        for name, env, test, supported in FEATURES:
            with self.subTest(feature=name), \
                    mock.patch.object(rs, test, side_effect=AssertionError("ran")):
                for value, expected in (("0", False), ("1", True)):
                    rs._driver_ok.clear()
                    with mock.patch.dict(os.environ, {env: value}):
                        self.assertIs(supported(), expected)

    def test_result_is_decided_once(self):
        for name, env, test, supported in FEATURES:
            with self.subTest(feature=name), mock.patch.dict(os.environ, {env: ""}), \
                    mock.patch.object(rs, test, return_value=False) as probe:
                self.assertFalse(supported())
                self.assertFalse(supported())
                self.assertEqual(probe.call_count, 1)

    def test_failed_driver_test_turns_the_feature_off(self):
        for name, env, test, supported in FEATURES:
            with self.subTest(feature=name), mock.patch.dict(os.environ, {env: ""}), \
                    mock.patch.object(rs, test, side_effect=RuntimeError("no GL")):
                self.assertFalse(supported())


def _counts(image):
    image = image.astype(int)
    white = np.count_nonzero(image.min(axis=2) > 240)
    # Lobe colours at 55 % over white are pale: about (220, 140, 145) and (192, 216, 230).
    red = np.count_nonzero((image[:, :, 0] > image[:, :, 1] + 25)
                           & (image[:, :, 0] > image[:, :, 2] + 25))
    blue = np.count_nonzero((image[:, :, 2] > image[:, :, 0] + 25)
                            & (image[:, :, 1] > image[:, :, 0] + 10))
    return white, red, blue


@unittest.skipIf(h.SKIP_REASON, h.SKIP_REASON or "")
class ViewerFrameTest(_CleanCache):
    """Whatever the driver tests decide, the viewer shows its background and both lobes."""

    def _check(self, opacity):
        with mock.patch.dict(os.environ, {rs.FXAA_ENV: "", rs.DEPTH_PEELING_ENV: ""}):
            v = h.make_viewer([h.make_cube(n=32)])
        try:
            v.surface_opacity = opacity
            v.update_visualization()
            h.set_fixed_camera(v)
            image = h.render(v)
            ren = v.plotter.renderer
            self.assertEqual(bool(ren.GetUseFXAA()), rs.fxaa_supported())
            if not rs.depth_peeling_supported():
                self.assertFalse(ren.GetLastRenderingUsedDepthPeeling())
            white, red, blue = _counts(image)
            self.assertGreater(white, image.shape[0] * image.shape[1] // 4, "background missing")
            self.assertGreater(red, 1000, "positive lobe missing")
            self.assertGreater(blue, 1000, "negative lobe missing")
        finally:
            v.plotter.close(); v.cube_store.close()

    def test_opaque_lobes_are_drawn(self):
        self._check(1.0)

    def test_translucent_lobes_are_drawn(self):
        self._check(0.55)


if __name__ == "__main__":
    unittest.main()
