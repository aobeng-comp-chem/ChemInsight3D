"""
Bond indices in the viewer: the button follows the cube's source file, the
window shows the computed matrix in the chosen basis (AO, or an NBO basis
for NBO sources), and "Label bonds in 3D view" writes one label per drawn
bond, or per bond ticked in the table, that survives a redraw.
"""
import os
import time
import unittest

import numpy as np

from viewer_harness import BOHR, FECO5_FCHK, SKIP_REASON, make_cube, make_viewer

if SKIP_REASON is None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication


def wait_for_bond_orders(v, timeout=60.0):
    end = time.time() + timeout
    while v._bond_order_thread is not None and time.time() < end:
        QApplication.processEvents()
        time.sleep(0.02)
    QApplication.processEvents()
    assert v._bond_order_thread is None, "bond orders did not finish"


@unittest.skipIf(SKIP_REASON is not None or not os.path.isfile(FECO5_FCHK),
                 SKIP_REASON or "Fe(CO)5 fixture missing")
class BondOrderViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import fchk_read
        _ene, occ, _, _ = fchk_read.get_orbital_energies_and_occupations_fchk(FECO5_FCHK)
        homo = int(np.count_nonzero(np.asarray(occ) > 0.5))
        cls.result = fchk_read.compute_cube_data_fchk(
            FECO5_FCHK, [homo], "alpha", 40, 4.0, BOHR)[0]
        cls.result["source_details"] = {"source_type": "fchk", "source_path": FECO5_FCHK}

    def setUp(self):
        self.v = make_viewer([])
        self.v._load_computed_cubes([dict(self.result)])
        self.addCleanup(self.v.plotter.close)
        self.addCleanup(lambda: self.v._bond_order_dialog and self.v._bond_order_dialog.close())

    def open_dialog(self):
        self.v.show_bond_orders_dialog()
        wait_for_bond_orders(self.v)
        dlg = self.v._bond_order_dialog
        self.assertIsNotNone(dlg)
        return dlg

    def test_source_is_the_fchk(self):
        self.assertEqual(self.v._bond_order_source(), FECO5_FCHK)

    def test_dialog_lists_the_carbonyl_bonds(self):
        dlg = self.open_dialog()
        orders = sorted(float(dlg.bond_table.item(r, 3).text())
                        for r in range(dlg.bond_table.rowCount()))
        self.assertEqual(sum(o > 2.0 for o in orders), 5)          # five C-O
        self.assertIn("Mayer bond indices, AO basis", dlg.report_text())
        self.assertEqual([dlg.basis_combo.itemData(i) for i in range(dlg.basis_combo.count())],
                         [None, "computed:NAO"])                    # fchk: AO, computed NAO
        self.assertEqual([dlg.method_combo.itemData(i) for i in range(dlg.method_combo.count())],
                         ["mayer", "wiberg", "nm"])                 # every method in AO too
        self.assertEqual(dlg.method, "mayer")

    def test_computed_nao_basis(self):
        dlg = self.open_dialog()
        self.assertEqual(dlg.basis_combo.itemText(1), "NAO (computed)")
        dlg.basis_combo.setCurrentIndex(1)
        wait_for_bond_orders(self.v)
        self.assertEqual([dlg.method_combo.itemData(i) for i in range(dlg.method_combo.count())],
                         ["mayer", "wiberg", "nm"])
        self.assertAlmostEqual(dlg.matrix()[1, 2], 2.108, delta=0.01)     # NBO 7: 2.1083
        self.assertIn("NAOs built from this file's density", dlg.note_label.text())

    def test_result_is_reused(self):
        self.open_dialog()
        first = self.v._bond_order_results[(FECO5_FCHK, None)]
        self.v._bond_order_dialog.close()
        self.v._bond_order_dialog = None
        self.v.show_bond_orders_dialog()
        self.assertIsNone(self.v._bond_order_thread)              # nothing recomputed
        self.assertIs(self.v._bond_order_dialog.result, first)

    def test_labels_follow_the_checkbox_and_survive_a_redraw(self):
        v = self.v
        dlg = self.open_dialog()
        self.assertEqual(v.bond_order_actors, [])
        dlg.overlay_check.setChecked(True)
        n_bonds = len(v._drawn_bond_pairs(v.cubes[v.current_cube_index]))
        self.assertEqual(n_bonds, 10)                              # 5 Fe-C + 5 C-O
        self.assertEqual(len(v.bond_order_actors), n_bonds)
        texts = {a.GetInput() for a in v.bond_order_actors}
        self.assertIn(f"{dlg.matrix()[1, 2]:.2f}", texts)
        v.update_visualization()
        self.assertEqual(len(v.bond_order_actors), n_bonds)
        dlg.overlay_check.setChecked(False)
        self.assertEqual(v.bond_order_actors, [])

    def test_labels_sit_in_front_of_the_scene_and_above_their_bond(self):
        # Under the parallel projection each label is moved straight toward
        # the camera, past every lobe and atom, so nothing can hide it.
        v = self.v
        self.open_dialog().overlay_check.setChecked(True)
        v.plotter.render()
        cam = v.plotter.renderer.GetActiveCamera()
        dop = np.array(cam.GetDirectionOfProjection())
        coords = np.asarray(v.cubes[v.current_cube_index]["coordinates"], dtype=float)
        centre, radius = v._scene_sphere(coords)
        for actor, (i, j) in zip(v.bond_order_actors, v._bond_label_pairs):
            pos = np.array(actor.GetPosition())
            self.assertLess(np.dot(pos - centre, dop), -radius)        # in front of everything
            mid = (coords[i] + coords[j]) / 2
            lateral = (pos - mid) - np.dot(pos - mid, dop) * dop
            self.assertLess(np.linalg.norm(lateral), 1e-9)             # same spot on screen
            self.assertGreater(actor.GetDisplayOffset()[1], 0)         # lifted off the bond
            self.assertEqual(actor.GetTextProperty().GetBackgroundOpacity(), 0)   # no box

    def test_only_checked_bonds_are_labelled(self):
        v = self.v
        dlg = self.open_dialog()
        dlg.overlay_check.setChecked(True)
        self.assertEqual(len(v.bond_order_actors), 10)             # all drawn bonds
        t = dlg.bond_table
        rows = {t.item(r, dlg.LABEL_COL).data(Qt.UserRole): r for r in range(t.rowCount())}
        t.item(rows[(1, 2)], dlg.LABEL_COL).setCheckState(Qt.Checked)
        self.assertTrue(dlg.label_checked_only)                    # ticking switches mode
        self.assertEqual(v._bond_label_pairs, [(1, 2)])
        self.assertEqual(v.bond_order_actors[0].GetInput(), f"{dlg.matrix()[1, 2]:.2f}")
        v.update_visualization()                                   # survives a redraw
        self.assertEqual(v._bond_label_pairs, [(1, 2)])
        dlg.threshold_spin.setValue(dlg.threshold_spin.value() + 0.01)
        self.assertEqual(v._bond_label_pairs, [(1, 2)])            # ticks kept on refill
        t.item(rows[(1, 2)], dlg.LABEL_COL).setCheckState(Qt.Unchecked)
        self.assertEqual(v.bond_order_actors, [])
        dlg.label_combo.setCurrentIndex(0)                         # back to all
        self.assertEqual(len(v.bond_order_actors), 10)


NBO_47 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "test_files", "closed-shell", "cfour", "MOLDEN.47")


@unittest.skipIf(SKIP_REASON is not None or not os.path.isfile(NBO_47)
                 or not os.path.isfile(NBO_47[:-3] + ".33"),
                 SKIP_REASON or "Fe(CO)5 NBO fixtures missing")
class NBOBasisViewerTests(unittest.TestCase):
    def setUp(self):
        import nbo_read
        basis, coords, atom_info = nbo_read.load_basis_headless(NBO_47)
        result = nbo_read.compute_cube_data(basis, coords, atom_info, [48], NBO_47[:-3] + ".40",
                                            "alpha", 30, 4.0, BOHR)[0]
        result["source_details"] = {"source_type": "NBO", "source_path": NBO_47[:-3] + ".40",
                                    "basis_source_path": NBO_47}
        self.v = make_viewer([])
        self.v._load_computed_cubes([result])
        self.addCleanup(self.v.plotter.close)
        self.addCleanup(lambda: self.v._bond_order_dialog and self.v._bond_order_dialog.close())

    def test_bases_offered_and_every_basis_gives_every_method(self):
        v = self.v
        v.show_bond_orders_dialog()
        wait_for_bond_orders(v)
        dlg = v._bond_order_dialog
        labels = [dlg.basis_combo.itemText(i) for i in range(dlg.basis_combo.count())]
        self.assertEqual(labels[0], "AO")
        self.assertEqual(labels[1], "NAO (MOLDEN.33)")             # NAO first
        self.assertEqual(labels[-1], "NAO (computed)")
        self.assertIsNone(dlg.basis)                                # AO is the default
        self.assertEqual([dlg.method_combo.itemData(i) for i in range(dlg.method_combo.count())],
                         ["mayer", "wiberg", "nm"])
        self.assertFalse(any("NBO" in l or "MO (" in l for l in labels))   # not atom-centred
        dlg.basis_combo.setCurrentIndex(1)
        self.assertIsNone(dlg.result)                               # busy until computed
        wait_for_bond_orders(v)
        self.assertEqual([dlg.method_combo.itemData(i) for i in range(dlg.method_combo.count())],
                         ["mayer", "wiberg", "nm"])
        self.assertEqual(dlg.method, "mayer")                       # kept from AO
        self.assertAlmostEqual(dlg.matrix()[1, 2], 2.1083, places=4)    # = NAO Wiberg
        dlg.method_combo.setCurrentIndex(1)
        self.assertAlmostEqual(dlg.matrix()[1, 2], 2.1083, places=4)    # NBO 7 NAO Wiberg C-O
        dlg.method_combo.setCurrentIndex(2)
        self.assertAlmostEqual(dlg.matrix()[1, 2], 2.4584, places=4)    # nbotools NM C-O
        self.assertIn("Nalewajski–Mrozek bond indices, NAOs (MOLDEN.33) basis", dlg.report_text())
        dlg.basis_combo.setCurrentIndex(0)                          # back to AO: cached
        self.assertIsNone(v._bond_order_thread)
        self.assertEqual(dlg.method, "nm")                          # method kept
        dlg.method_combo.setCurrentIndex(0)
        self.assertAlmostEqual(dlg.matrix()[1, 2], 2.3771, places=4)


@unittest.skipIf(SKIP_REASON is not None, SKIP_REASON)
class NoSourceTests(unittest.TestCase):
    def test_a_plain_cube_has_no_bond_order_source(self):
        v = make_viewer([make_cube()])
        self.addCleanup(v.plotter.close)
        self.assertIsNone(v._bond_order_source())
        v.set_bond_order_overlay("elsewhere.fchk", np.eye(3))
        self.assertEqual(v.bond_order_actors, [])                 # not this cube's source


if __name__ == "__main__":
    unittest.main()
