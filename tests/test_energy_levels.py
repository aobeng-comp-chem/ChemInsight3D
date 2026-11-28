"""
Energy levels and density of states (energy_levels.py), and the diagram
window linked to an orbital picker (energy_diagram_dialog.py).
"""
import os
import unittest

import numpy as np

from analysis import energy_levels as el
from viewer_harness import SKIP_REASON

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FECO5_FCHK = os.path.join(REPO, "test_files", "closed-shell", "gaussian", "feco5-hf.fchk")

E = np.array([-1.0, -0.5, -0.30, -0.30004, 0.1, 0.25, 0.25])
OCC = np.array([2, 2, 2, 2, 0, 0, 0], dtype=float)


class LevelTests(unittest.TestCase):
    def test_frontier_and_gap(self):
        self.assertEqual(el.frontier(E, OCC), (2, 4))      # -0.30 lies above -0.30004
        self.assertAlmostEqual(el.gap(E, OCC), 0.1 - (-0.30))

    def test_frontier_by_energy_not_position(self):
        e = np.array([-0.2, -0.5, 0.3])
        occ = np.array([0.0, 1.0, 1.0])                     # not aufbau
        self.assertEqual(el.frontier(e, occ), (2, 0))
        self.assertIsNone(el.gap(e, np.zeros(3)))

    def test_degenerate_groups_and_positions(self):
        groups = el.degenerate_groups(E)
        self.assertEqual(groups, [[0], [1], [3, 2], [4], [5, 6]])
        pos = el.level_positions(E, width=1.0, spacing=0.1)
        np.testing.assert_allclose(pos[0], (-0.5, 0.5))     # alone: full width
        self.assertLess(pos[3][1], pos[2][0])               # side by side, no overlap
        self.assertAlmostEqual(pos[5][0], -0.5)
        self.assertAlmostEqual(pos[6][1], 0.5)

    def test_window_brackets_the_frontier_levels(self):
        # Levels are counted one by one, so the HOMO's near-degenerate partner
        # is the first level below it and -0.5 the second.
        lo, hi = el.window(E, OCC, below=2, above=1)
        self.assertLess(lo, -0.5)
        self.assertGreater(lo, -1.0)
        self.assertGreater(hi, 0.25)

    def test_dos_integrates_to_the_number_of_levels(self):
        grid = np.linspace(-3, 3, 6001)
        dos = el.density_of_states(E, grid, fwhm=0.05)
        self.assertAlmostEqual(np.trapezoid(dos, grid), len(E), places=4)
        half = el.density_of_states([0.0], np.array([0.0, 0.025]), fwhm=0.05)
        self.assertAlmostEqual(half[1] / half[0], 0.5, places=6)   # FWHM really is the full width
        with self.assertRaises(ValueError):
            el.density_of_states(E, grid, fwhm=0.0)


@unittest.skipIf(SKIP_REASON is not None or not os.path.isfile(FECO5_FCHK),
                 SKIP_REASON or "Fe(CO)5 fixture missing")
class DiagramDialogTests(unittest.TestCase):
    def setUp(self):
        import ChemInsight3D as ci
        self.picker = ci._FchkOrbitalPickerDialog(FECO5_FCHK)
        self.addCleanup(self.picker.close)
        self.dlg = ci._open_energy_diagram(self.picker)
        self.addCleanup(self.dlg.close)

    def test_clicking_a_level_ticks_the_orbital(self):
        homo, _ = el.frontier(self.picker.ene_alpha, self.picker.occ_alpha)
        self.assertFalse(self.picker._checkboxes[homo].isChecked())
        self.dlg.toggle(0, homo)
        self.assertTrue(self.picker._checkboxes[homo].isChecked())
        self.assertIn(f"orbital {homo + 1}", self.dlg.info_label.text())
        self.dlg.toggle(0, homo)
        self.assertFalse(self.picker._checkboxes[homo].isChecked())

    def test_picker_selection_is_highlighted(self):
        from PyQt5.QtWidgets import QApplication
        from dialogs import energy_diagram as edd
        self.picker._select_occupied()
        QApplication.processEvents()
        self.dlg.redraw()
        lc, _ = self.dlg._collections[0]
        colors = [tuple(c) for c in lc.get_colors()]
        from matplotlib.colors import to_rgba
        n_selected = sum(c == to_rgba(edd.SELECTED) for c in colors)
        self.assertEqual(n_selected, int((self.picker.occ_alpha > 0.3).sum()))

    def test_reopening_reuses_the_window(self):
        import ChemInsight3D as ci
        self.assertIs(ci._open_energy_diagram(self.picker), self.dlg)

    def test_unit_change_rescales_the_axis(self):
        lo_ha = self.dlg.figure.axes[0].get_ylim()[0]
        self.dlg.unit_combo.setCurrentText("eV")
        lo_ev = self.dlg.figure.axes[0].get_ylim()[0]
        self.assertAlmostEqual(lo_ev / lo_ha, el.HARTREE_TO["eV"], places=3)
        self.assertAlmostEqual(self.dlg.fwhm_spin.value(), 0.5, places=3)


if __name__ == "__main__":
    unittest.main()
