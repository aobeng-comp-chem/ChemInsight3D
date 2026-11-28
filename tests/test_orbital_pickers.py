"""The NBO, fchk and Molden orbital pickers, which share _OrbitalPickerBase."""
import os
import unittest

from viewer_harness import SKIP_REASON

if SKIP_REASON is None:
    from dialogs import orbitals as op

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFOUR = os.path.join(REPO, "test_files", "closed-shell", "cfour")
FECO5_FCHK = os.path.join(REPO, "test_files", "closed-shell", "gaussian", "feco5-hf.fchk")
FECO5_MOLDEN = os.path.join(CFOUR, "MOLDEN_new.molden")
FECO5_47, FECO5_NBO = os.path.join(CFOUR, "MOLDEN.47"), os.path.join(CFOUR, "MOLDEN.37")
WATER_47 = os.path.join(REPO, "test_files", "open", "water-b3lpy-def2tzvp-nbo.47")
WATER_KEY = os.path.join(REPO, "test_files", "open", "water-b3lpy-def2tzvp-nbo.40")


def _missing(*paths):
    return not all(os.path.isfile(p) for p in paths)


@unittest.skipIf(SKIP_REASON is not None, SKIP_REASON or "")
class PickerCase(unittest.TestCase):
    def open(self, factory):
        dlg = factory()
        self.addCleanup(dlg.deleteLater)
        return dlg

    def check_common(self, dlg, path, type_label, thread_class):
        self.assertGreater(dlg.nbas, 0)
        self.assertEqual(len(dlg._checkboxes), dlg.nbas)
        self.assertIn(os.path.basename(path), dlg.windowTitle())
        self.assertEqual(dlg.source_path, path)
        self.assertEqual(dlg._type_label(), type_label)

        # Energy labels follow the unit.
        dlg.unit_combo.setCurrentText("eV")
        self.assertIn(" eV ", dlg._info_labels[0].text())
        dlg.unit_combo.setCurrentText("Ha")
        self.assertIn(" Ha ", dlg._info_labels[0].text())

        # Quick selection.
        dlg._select_occupied()
        occupied = [i + 1 for i, occ in enumerate(dlg.occ_alpha) if occ > 0.3]
        self.assertEqual(dlg._selected_indices(), occupied)
        dlg._apply_range("1, 3-4, x, 99999")
        self.assertEqual(dlg._selected_indices(), [1, 3, 4])
        dlg._select_none()
        self.assertEqual(dlg._selected_indices(), [])

        thread = dlg._make_compute_thread([1], "alpha", 50, 4.0)
        self.addCleanup(thread.deleteLater)
        self.assertIsInstance(thread, thread_class)
        self.assertEqual((thread.orbital_indices, thread.spin, thread.grid_quality, thread.ext_dist),
                         ([1], "alpha", 50, 4.0))


class FormatTests(PickerCase):
    @unittest.skipIf(_missing(FECO5_FCHK), "fchk fixture missing")
    def test_fchk(self):
        dlg = self.open(lambda: op._FchkOrbitalPickerDialog(FECO5_FCHK))
        self.check_common(dlg, FECO5_FCHK, "CMO (fchk)", op._FchkComputeThread)
        self.assertEqual(dlg._localization_path(), FECO5_FCHK)
        self.assertIsNone(dlg.spin_combo)

    @unittest.skipIf(_missing(FECO5_MOLDEN), "Molden fixture missing")
    def test_molden(self):
        dlg = self.open(lambda: op._MoldenOrbitalPickerDialog(FECO5_MOLDEN))
        self.check_common(dlg, FECO5_MOLDEN, "CMO (molden)", op._MoldenComputeThread)
        self.assertEqual(dlg._localization_path(), FECO5_MOLDEN)

    @unittest.skipIf(_missing(FECO5_47, FECO5_NBO), "NBO fixture missing")
    def test_nbo_key_file(self):
        basis31 = os.path.splitext(FECO5_47)[0] + ".31"
        dlg = self.open(lambda: op._OrbitalPickerDialog(basis31, FECO5_NBO))
        self.check_common(dlg, FECO5_NBO, dlg.orbital_type, op._ComputeThread)
        self.assertNotEqual(dlg.orbital_type, "UNKNOWN")
        self.assertEqual(dlg._localization_path(), FECO5_47)     # the .47, even from a .31
        self.assertEqual(dlg.minimumWidth(), 900)


@unittest.skipIf(_missing(WATER_47, WATER_KEY), "open-shell NBO fixture missing")
class OpenShellTests(PickerCase):
    def test_alpha_and_beta_pages(self):
        dlg = self.open(lambda: op._OrbitalPickerDialog(WATER_47, WATER_KEY))
        self.assertTrue(dlg._has_beta())
        self.assertEqual(len(dlg._checkboxes_beta), dlg.nbas)
        self.assertEqual(dlg._spin(), "alpha")
        dlg._apply_range("2")
        dlg._beta_btn.click()
        self.assertEqual(dlg._spin(), "beta")
        self.assertIs(dlg._active_checkboxes(), dlg._checkboxes_beta)
        self.assertEqual(dlg._selected_indices(), [])            # alpha's pick stays on alpha
        dlg._apply_range("3")
        self.assertEqual(dlg._selected_indices(), [3])
        dlg._alpha_btn.click()
        self.assertEqual(dlg._selected_indices(), [2])
        dlg.unit_combo.setCurrentText("kcal/mol")
        self.assertIn("kcal/mol", dlg._info_labels_beta[0].text())


if __name__ == "__main__":
    unittest.main()
