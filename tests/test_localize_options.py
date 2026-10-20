"""
The Localize Orbitals dialog offers Pipek-Mezey and Boys, and the worker
thread passes the chosen method on.
"""
import os
import unittest

from viewer_harness import SKIP_REASON

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FECO5_MOLDEN = os.path.join(REPO, "test_files", "closed-shell", "cfour", "MOLDEN_new.molden")

if SKIP_REASON is None:
    import ChemInsight3D as ci


@unittest.skipIf(SKIP_REASON is not None, SKIP_REASON)
class LocalizeOptionsTests(unittest.TestCase):
    def setUp(self):
        self.dlg = ci._LocalizeOptionsDialog(40)
        self.addCleanup(self.dlg.close)

    def test_methods_offered(self):
        offered = [self.dlg.method_combo.itemData(i) for i in range(self.dlg.method_combo.count())]
        self.assertEqual(offered, ["pm", "boys"])
        self.assertEqual(self.dlg.method(), "pm")

    def test_every_space_is_available_for_boys(self):
        self.dlg.method_combo.setCurrentIndex(self.dlg.method_combo.findData("boys"))
        self.dlg.virt_radio.setChecked(True)
        self.assertTrue(self.dlg.virt_radio.isEnabled())
        self.assertEqual(self.dlg.selection(), ("virtual", None))

    @unittest.skipUnless(os.path.exists(FECO5_MOLDEN), "Fe(CO)5 fixture not present")
    def test_thread_passes_the_method(self):
        thread = ci._LocalizeThread(FECO5_MOLDEN, "alpha", "occupied_valence", None, method="boys")
        out = []
        thread.localized.connect(out.append)
        thread.error.connect(out.append)
        thread.run()                                    # synchronously, in this thread
        self.assertTrue(out and isinstance(out[0], dict), out)
        self.assertEqual(out[0]["method"], "boys")
        self.assertIn("_BOYS_", out[0]["label_base"])


if __name__ == "__main__":
    unittest.main()
