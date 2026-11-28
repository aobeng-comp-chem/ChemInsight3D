"""
Animation export (animation_export.py: GIF, MP4) and 3D model export
(model_export.py: glTF, OBJ, PLY, STL), on their own and from the viewer.
"""
import builtins
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from exports import animation as ae
from viewer_harness import SKIP_REASON, make_cube, make_viewer


def frames(n=3, h=31, w=41, alpha=False):
    out = []
    for k in range(n):
        f = np.zeros((h, w, 4 if alpha else 3), dtype=np.uint8)
        f[..., k % 3] = 200
        if alpha:
            f[..., 3] = 255
            f[:5, :5, 3] = 0                                # a transparent corner
        out.append(f)
    return out


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="ci3d-export-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def path(self, name):
        return os.path.join(self.dir, name)


class AnimationTests(TempDirCase):
    def test_gif_frames_and_timing(self):
        p = self.path("a.gif")
        self.assertEqual(ae.write_animation(frames(), p, seconds_per_frame=0.5), 3)
        with Image.open(p) as im:
            self.assertEqual(im.n_frames, 3)
            self.assertEqual(im.info["duration"], 500)
            self.assertEqual(im.info.get("loop"), 0)
            im.seek(1)
            self.assertGreater(im.convert("RGB").getpixel((20, 15))[1], 150)   # 2nd frame green

    def test_alpha_is_composited_onto_the_background(self):
        rgb = ae._rgb(frames(1, alpha=True)[0], background=(10, 20, 30))
        self.assertEqual(tuple(rgb[0, 0]), (10, 20, 30))
        self.assertEqual(tuple(rgb[20, 20]), (200, 0, 0))

    def test_odd_sizes_are_padded_to_even(self):
        self.assertEqual(ae._even(frames(1)[0]).shape[:2], (32, 42))

    @unittest.skipUnless(ae.mp4_available(), "imageio-ffmpeg not installed")
    def test_mp4_is_written_and_readable(self):
        import imageio_ffmpeg
        p = self.path("a.mp4")
        self.assertEqual(ae.write_animation(frames(), p, seconds_per_frame=0.3), 3)
        reader = imageio_ffmpeg.read_frames(p)
        meta = next(reader)
        self.assertEqual(tuple(meta["size"]), (42, 32))
        n = sum(1 for _ in reader)
        self.assertEqual(n, 3 * round(0.3 * ae.VIDEO_FPS))

    def test_without_imageio_ffmpeg_mp4_is_off_and_gif_still_works(self):
        # imageio-ffmpeg is optional when running from source.
        real_import = builtins.__import__

        def no_ffmpeg(name, *args, **kwargs):
            if name == "imageio_ffmpeg":
                raise ImportError("not installed")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", no_ffmpeg):
            self.assertFalse(ae.mp4_available())
            with self.assertRaises(RuntimeError):
                ae.write_animation(frames(2), self.path("a.mp4"))
            self.assertEqual(ae.write_animation(frames(2), self.path("a.gif")), 2)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            ae.write_animation([], self.path("a.gif"))
        with self.assertRaises(ValueError):
            ae.write_animation(frames(), self.path("a.avi"))
        with self.assertRaises(ValueError):
            ae._rgb(np.zeros((4, 4), dtype=np.uint8))


class ModelTests(TempDirCase):
    def parts(self):
        import pyvista as pv
        red, blue = pv.Sphere(center=(0, 0, 0)), pv.Sphere(center=(2, 0, 0))
        red.point_data["colors"] = np.tile([255, 0, 0], (red.n_points, 1)).astype(np.uint8)
        blue.point_data["colors"] = np.tile([0, 0, 255], (blue.n_points, 1)).astype(np.uint8)
        return [{"name": "lobe", "mesh": pv.Sphere(radius=0.3, center=(1, 1, 0)),
                 "color": (0.9, 0.2, 0.2), "opacity": 0.7},
                {"name": "atoms", "mesh": pv.merge([red, blue]), "color": None}]

    def test_split_by_color(self):
        from exports import model as me
        pieces = me.split_by_color(self.parts()[1])
        self.assertEqual(sorted(p["color"] for p in pieces), [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0)])

    def test_every_format(self):
        from exports import model as me
        import pyvista as pv
        for fmt in me.FORMATS:
            with self.subTest(fmt=fmt):
                p = self.path(f"scene.{fmt}")
                me.export_model(self.parts(), p, scale=0.5)
                self.assertGreater(os.path.getsize(p), 1000)
        g = json.load(open(self.path("scene.gltf")))
        colors = sorted(tuple(m["pbrMetallicRoughness"]["baseColorFactor"]) for m in g["materials"])
        self.assertIn((0.0, 0.0, 1.0, 1.0), colors)
        self.assertTrue(any(abs(c[3] - 0.7) < 1e-6 for c in colors))
        self.assertIn("NORMAL", g["meshes"][0]["primitives"][0]["attributes"])
        mtl = open(self.path("scene.mtl")).read()
        self.assertNotIn("\nTr ", mtl)
        self.assertIn("\nd 1", mtl)
        ply = pv.read(self.path("scene.ply"))
        self.assertIn("RGB", ply.array_names)
        np.testing.assert_allclose(ply.bounds[1], 1.25, atol=1e-3)        # scaled by 0.5

    def test_empty_scene_and_bad_format(self):
        from exports import model as me
        with self.assertRaises(ValueError):
            me.export_model([], self.path("x.stl"))
        with self.assertRaises(ValueError):
            me.export_model(self.parts(), self.path("x.fbx"))


@unittest.skipIf(SKIP_REASON is not None, SKIP_REASON)
class ViewerExportTests(TempDirCase):
    def setUp(self):
        super().setUp()
        self.v = make_viewer([make_cube(), make_cube(axis=1)], size=(200, 160))
        self.addCleanup(self.v.plotter.close)

    def test_animation_from_the_viewer(self):
        p = self.path("orbitals.gif")
        n = self.v._write_animation({"path": p, "format": "gif", "scale": 1,
                                     "seconds_per_frame": 0.2})
        self.assertEqual(n, 2)
        with Image.open(p) as im:
            self.assertEqual(im.n_frames, 2)
        self.assertEqual(self.v.current_cube_index, 0)                 # restored

    def test_png_sequence_still_works(self):
        saved = self.v._write_image_sequence(
            {"folder": self.dir, "prefix": "f", "scale": 1, "transparent": False})
        self.assertEqual([os.path.basename(s) for s in saved], ["f_0001.png", "f_0002.png"])

    def test_model_from_the_viewer(self):
        parts = self.v._scene_model_parts()
        names = {p["name"].split("_")[0] for p in parts}
        self.assertTrue({"lobe", "atoms"} <= names)
        p = self.path("scene.ply")
        self.v.write_model(p)
        import pyvista as pv
        mesh = pv.read(p)
        coords = np.asarray(self.v.cubes[0]["coordinates"]) * 0.529177          # in angstrom
        self.assertLess(mesh.bounds[0], coords[:, 0].min())
        self.assertGreater(mesh.bounds[1], coords[:, 0].max())


if __name__ == "__main__":
    unittest.main()
