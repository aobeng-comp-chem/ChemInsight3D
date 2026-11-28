"""
The 2D contour viewer: level, slice and stick rules (contour_plot.py), and the
dialog drawing a ligand and a metal orbital the way contour figures in papers
do (solid red/blue and dashed green/orange, levels at 0.03 * 2**n, split
metal/ligand sticks, no axes).
"""
import os
import shutil
import tempfile
import unittest

import numpy as np

from rendering import contour as cp
from viewer_harness import BOHR, SKIP_REASON, make_cube, make_viewer

# CeCl6-like octahedron in bohr: Ce at the centre, Cl on the axes
CECL6 = [(58, 0.0, 0.0, 0.0)] + [(17, *v) for v in (
    (4.6, 0, 0), (-4.6, 0, 0), (0, 4.6, 0), (0, -4.6, 0), (0, 0, 4.6), (0, 0, -4.6))]


class LevelTests(unittest.TestCase):
    def test_geometric_levels_double(self):
        np.testing.assert_allclose(cp.contour_levels("geometric", 0.03, 6),
                                   [0.03, 0.06, 0.12, 0.24, 0.48, 0.96])
        np.testing.assert_allclose(cp.contour_levels("geometric", 0.01, 3, ratio=3),
                                   [0.01, 0.03, 0.09])

    def test_linear_levels(self):
        np.testing.assert_allclose(cp.contour_levels("linear", 0.06, 3), [0.02, 0.04, 0.06])

    def test_bad_input(self):
        self.assertEqual(cp.contour_levels("geometric", 0.03, 0).size, 0)
        with self.assertRaises(ValueError):
            cp.contour_levels("log", 0.03, 4)
        with self.assertRaises(ValueError):
            cp.contour_levels("geometric", 0.03, 4, ratio=1.0)

    def test_signed_levels_drop_what_the_slice_never_reaches(self):
        pos, neg = cp.signed_levels([0.03, 0.06, 0.12, 0.24], -0.07, 0.2)
        np.testing.assert_allclose(pos, [0.03, 0.06, 0.12])
        np.testing.assert_allclose(neg, [-0.06, -0.03])        # ascending, as matplotlib needs
        pos, neg = cp.signed_levels([0.03], 0.0, 0.5)
        self.assertEqual(neg.size, 0)


class MoleculeRuleTests(unittest.TestCase):
    def test_metals(self):
        for z in (3, 13, 26, 58, 92, 96):
            self.assertTrue(cp.is_metal(z), z)
        for z in (1, 6, 14, 17, 32, 51, 53):
            self.assertFalse(cp.is_metal(z), z)

    def test_plane_bonds_and_split_sticks(self):
        bonds = [dict(an1=58, an2=17, c1=(0, 0, 0), c2=(4.6, 0, 0)),
                 dict(an1=58, an2=17, c1=(0, 0, 0), c2=(0, 4.6, 0))]
        in_plane = cp.plane_bonds(bonds, axis=1, coord=0.0, tol=0.3, scale=BOHR)
        self.assertEqual(len(in_plane), 1)
        p1, p2, an1, an2 = in_plane[0]
        np.testing.assert_allclose(p2, [4.6 * BOHR, 0, 0])
        (s1, e1, c1), (s2, e2, c2) = cp.split_stick(p1, p2, an1, an2, "gold", "lightgreen")
        self.assertEqual((c1, c2), ("gold", "lightgreen"))
        np.testing.assert_allclose(e1, s2)
        np.testing.assert_allclose(e1, (p1 + p2) / 2)

    def test_best_slice_follows_the_largest_values(self):
        ax = np.arange(30)
        vol = np.exp(-((ax[None, :, None] - 21) ** 2) / 4.0) * np.ones((5, 30, 7))
        self.assertEqual(cp.best_slice_index([vol], axis=1), 21)
        self.assertEqual(cp.best_slice_index([vol, -2 * vol], axis=1), 21)


@unittest.skipIf(SKIP_REASON is not None, SKIP_REASON or "")
class ContourDialogTests(unittest.TestCase):
    def setUp(self):
        from dialogs.analysis import ContourViewerDialog
        ligand = make_cube(atoms=CECL6, axis=0, width=8.0, n=41, half=10.0)
        metal = make_cube(atoms=CECL6, axis=2, width=3.0, n=41, half=10.0)
        self.v = make_viewer([ligand, metal])
        self.addCleanup(self.v.plotter.close)
        self.dlg = ContourViewerDialog(self.v)
        self.addCleanup(self.dlg.deleteLater)
        self.dlg._cube_list.selectAll()             # cube0 = ligand, cube1 = metal; XZ plane

    def contour_sets(self):
        from matplotlib.contour import ContourSet
        return [c for c in self.dlg._ax.collections if isinstance(c, ContourSet)]

    def test_defaults_match_the_figure_style(self):
        from matplotlib.colors import to_hex
        sets = self.contour_sets()
        self.assertEqual(len(sets), 4)               # +/- for each cube
        styles = [(to_hex(s.get_edgecolor()[0]), s.levels[0] > 0) for s in sets]
        self.assertEqual(styles, [("#b2182b", True), ("#4393c3", False),
                                  ("#1b9e77", True), ("#d95f02", False)])
        self.assertEqual(self.dlg.style_for(0)["linestyle"], "solid")
        self.assertEqual(self.dlg.style_for(1)["linestyle"], "dashed")
        for s in sets:                               # levels are +/-0.03 * 2**n within the data
            ratios = np.abs(s.levels) / 0.03
            np.testing.assert_allclose(np.log2(ratios), np.round(np.log2(ratios)), atol=1e-12)

    def test_flip_sign_swaps_the_lobes(self):
        before = [s.levels.copy() for s in self.contour_sets()[:2]]
        self.dlg._cube_list.setCurrentRow(0)
        self.dlg._flip_chk.setChecked(True)
        after = [s.levels for s in self.contour_sets()[:2]]
        np.testing.assert_allclose(after[0], -before[1][::-1])

    def test_relative_levels_scale_with_the_slice_maximum(self):
        self.dlg._relative_chk.setChecked(True)
        top = max(s.levels.max() for s in self.contour_sets()[:2])
        self.assertAlmostEqual(top, 0.96, places=6)  # make_cube scales each cube to max |value| 1

    def test_sticks_in_the_plane_are_split_metal_gold_ligand_green(self):
        lines = self.dlg._ax.lines
        self.assertEqual(len(lines), 8)              # the 4 Ce-Cl bonds in XZ, two halves each
        self.assertEqual({l.get_color() for l in lines}, {"gold", "lightgreen"})
        for line in lines:                           # gold halves start at Ce (the origin)
            xs, ys = line.get_data()
            at_ce = np.hypot(xs, ys).min() < 1e-9
            self.assertEqual(line.get_color() == "gold", at_ce)
        self.dlg._mol_combo.setCurrentIndex(self.dlg._mol_combo.findData("sticks_all"))
        self.assertEqual(len(self.dlg._ax.lines), 12)
        self.dlg._mol_combo.setCurrentIndex(self.dlg._mol_combo.findData("none"))
        self.assertEqual(len(self.dlg._ax.lines), 0)

    def test_clean_mode_has_no_axes_or_title(self):
        self.assertTrue(self.dlg._ax.axison)
        self.dlg._clean_chk.setChecked(True)
        self.assertFalse(self.dlg._ax.axison)
        self.assertEqual(self.dlg._ax.get_title(), "")

    def test_auto_moves_to_the_slice_through_the_largest_values(self):
        from dialogs.analysis import ContourViewerDialog
        shifted = make_cube(atoms=CECL6, axis=0, centre=(0.0, 3.0, 0.0), n=41, half=10.0)
        v = make_viewer([shifted])
        self.addCleanup(v.plotter.close)
        dlg = ContourViewerDialog(v)
        self.addCleanup(dlg.deleteLater)
        dlg.auto_slice()
        self.assertAlmostEqual(dlg._plane_coordinate(v.cubes[0], dlg._slice_index(v.cubes[0])),
                               3.0 * BOHR, delta=0.5 * 20.0 / 40 * BOHR)

    def test_other_cubes_are_cut_at_the_same_coordinate(self):
        from dialogs.analysis import ContourViewerDialog
        a = make_cube(atoms=CECL6, n=41, half=10.0)
        far = dict(make_cube(atoms=CECL6, n=41, half=10.0))
        far["origin"] = np.asarray(far["origin"]) + np.array([0.0, 50.0, 0.0])
        v = make_viewer([a, far])
        self.addCleanup(v.plotter.close)
        dlg = ContourViewerDialog(v)
        self.addCleanup(dlg.deleteLater)
        dlg._cube_list.selectAll()
        self.assertEqual(dlg.last_skipped, ["cube1.cube"])
        self.assertIn("not on this plane", dlg._ax.get_title())

    def test_saves_transparent_svg_and_png(self):
        from unittest import mock
        tmp = tempfile.mkdtemp(prefix="ci3d-contour-")
        self.addCleanup(shutil.rmtree, tmp, True)
        self.dlg._clean_chk.setChecked(True)
        self.dlg._transparent_chk.setChecked(True)
        with mock.patch("dialogs.analysis.QMessageBox"):
            for name, white in (("c.svg", True), ("c.png", False)):
                self.dlg.save_to(os.path.join(tmp, name), white_bg=white)
        self.assertIn("<svg", open(os.path.join(tmp, "c.svg")).read(2000))
        from PIL import Image
        img = Image.open(os.path.join(tmp, "c.png"))
        self.assertEqual(img.mode, "RGBA")
        self.assertEqual(img.getpixel((0, 0))[3], 0)   # transparent corner


if __name__ == "__main__":
    unittest.main()
