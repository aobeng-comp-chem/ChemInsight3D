"""The dark/light interface theme: colour swap, live widgets, and the viewer's toggle."""
import unittest

from viewer_harness import SKIP_REASON, make_cube, make_viewer

if SKIP_REASON is None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QBrush, QColor
    from PyQt5.QtWidgets import (QApplication, QDialog, QLabel, QListWidget, QListWidgetItem,
                                 QMainWindow, QTableWidget)

    import ui_theme as ut


class RecolorTests(unittest.TestCase):
    def test_every_dark_colour_has_its_own_light_colour(self):
        import ui_theme as ut
        self.assertEqual(len(set(ut.DARK_TO_LIGHT.values())), len(ut.DARK_TO_LIGHT))
        self.assertFalse(set(ut.DARK_TO_LIGHT) & set(ut.DARK_TO_LIGHT.values()))

    def test_swap_and_back(self):
        import ui_theme as ut
        sheet = "QLabel { color:#CDD6F4; background:#1e1e2e; border:1px solid #123456; }"
        light = ut.recolor(sheet, ut.LIGHT)
        self.assertEqual(light, "QLabel { color:#4c4f69; background:#eff1f5; border:1px solid #123456; }")
        self.assertEqual(ut.recolor(light, ut.DARK), sheet.replace("#CDD6F4", "#cdd6f4"))
        self.assertNotIn("#1e1e2e", ut.base_style(ut.LIGHT))


@unittest.skipIf(SKIP_REASON is not None, SKIP_REASON or "")
class ThemeManagerTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance()
        self.manager = ut.ThemeManager(self.app)
        self.addCleanup(self._reset)
        self.dialog = QDialog()
        self.label = QLabel("<span style='color:#a6e3a1'>ok</span>", self.dialog)
        self.label.setStyleSheet("color:#cdd6f4;")
        self.list = QListWidget(self.dialog)
        item = QListWidgetItem("unsaved")
        item.setForeground(QBrush(QColor("#a6e3a1")))
        self.list.addItem(item)
        self.dialog.show()
        self.addCleanup(self.dialog.close)

    def _reset(self):
        self.manager.set_theme(ut.DARK)
        self.app.setStyleSheet("")
        self.manager.setParent(None)

    def test_light_swaps_and_dark_restores(self):
        self.manager.set_theme(ut.LIGHT)
        self.assertEqual(self.label.styleSheet(), "color:#4c4f69;")
        self.assertIn("#40a02b", self.label.text())
        self.assertEqual(self.list.item(0).foreground().color().name(), "#40a02b")
        self.assertIn("#eff1f5", self.app.styleSheet())

        self.manager.set_theme(ut.DARK)
        self.assertEqual(self.label.styleSheet(), "color:#cdd6f4;")
        self.assertIn("#a6e3a1", self.label.text())
        self.assertEqual(self.list.item(0).foreground().color().name(), "#a6e3a1")

    def test_stylesheets_set_while_light_are_swapped_too(self):
        self.manager.set_theme(ut.LIGHT)
        self.label.setStyleSheet("color:#89b4fa;")              # e.g. a swatch updated later
        self.assertEqual(self.label.styleSheet(), "color:#1e66f5;")
        late = QLabel(self.dialog)
        late.setStyleSheet("background:#181825;")              # a widget made after the switch
        late.show()                                            # swapped when first polished
        self.assertEqual(late.styleSheet(), "background:#dce0e8;")
        hidden = QDialog()
        hidden.setStyleSheet("background:#1e1e2e;")            # a dialog opened later
        hidden.show()
        self.addCleanup(hidden.close)
        self.assertEqual(hidden.styleSheet(), "background:#eff1f5;")
        self.manager.set_theme(ut.DARK)
        self.assertEqual(self.label.styleSheet(), "color:#89b4fa;")
        self.assertEqual(late.styleSheet(), "background:#181825;")

    def test_a_newer_stylesheet_is_not_overwritten_on_return_to_dark(self):
        self.manager.set_theme(ut.LIGHT)
        self.label.setStyleSheet("font-weight:bold;")           # no theme colours in it
        self.manager.set_theme(ut.DARK)
        self.assertEqual(self.label.styleSheet(), "font-weight:bold;")


@unittest.skipIf(SKIP_REASON is not None, SKIP_REASON or "")
class ViewerThemeTests(unittest.TestCase):
    def test_toggle_restyles_the_side_panel_and_comes_back(self):
        v = make_viewer([make_cube()])
        self.addCleanup(v.plotter.close)
        v.main_window = QMainWindow()
        v._test_side_panel = v._build_side_panel()
        self.addCleanup(lambda: QApplication.instance().setStyleSheet(""))
        dark = v.cube_list.styleSheet()
        self.assertIn("#181825", dark)

        v.toggle_ui_theme()
        self.assertEqual(v.ui_theme, ut.LIGHT)
        self.assertEqual(v.cube_list.styleSheet(), ut.recolor(dark, ut.LIGHT))
        self.assertEqual(v._ui_color("#a6e3a1"), "#40a02b")

        v.toggle_ui_theme()
        self.assertEqual(v.ui_theme, ut.DARK)
        self.assertEqual(v.cube_list.styleSheet(), dark)
        self.assertEqual(v._ui_color("#a6e3a1"), "#a6e3a1")
        v.main_window = None

    def test_an_unknown_source_file_is_flagged_in_the_theme_colour(self):
        v = make_viewer()
        self.addCleanup(v.plotter.close)
        table = QTableWidget(0, 2)
        v._populate_source_table(table, ["/nowhere/molecule.xyz", "/nowhere/orbital.cube"])
        self.assertEqual(table.item(0, 1).foreground().color().name(), "#f38ba8")
        self.assertEqual(table.item(1, 1).text(), "Cube")


if __name__ == "__main__":
    unittest.main()
