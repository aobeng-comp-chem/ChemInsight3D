"""Action menus dismiss before their callbacks, including nonmodal dialogs."""
from unittest import mock
import pytest
import viewer_harness as h

pytestmark=pytest.mark.skipif(h.SKIP_REASON is not None, reason=h.SKIP_REASON or "")


def setup_panel(viewer, builder):
    from PyQt5.QtWidgets import QMainWindow, QPushButton, QWidget, QApplication
    window=QMainWindow();window.resize(1200,900)
    viewer.main_window=window
    panel=QWidget(window);builder(panel)
    panel.adjustSize();button=QPushButton("Menu",window)
    button.setCheckable(True);button.setChecked(True)
    viewer._dropdowns={"test":{"panel":panel,"btn":button}}
    window.show();panel.show();QApplication.processEvents()
    assert panel.isVisible()
    return window,panel,button


def test_analysis_selection_closes_menu_before_opening_dialog():
    from PyQt5.QtWidgets import QPushButton
    v=h.make_viewer([h.make_cube(n=16)])
    window=None
    try:
        window,panel,anchor=setup_panel(v,v._build_analysis_content)
        with mock.patch.object(v,"open_scientific_analysis") as opened:
            # Verify visibility inside the callback, not merely after it returns.
            def check(tab):
                assert not panel.isVisible()
                assert not anchor.isChecked()
            opened.side_effect=check
            panel.findChildren(QPushButton)[0].click()
            opened.assert_called_once_with(0)
        assert not panel.isVisible()
    finally:
        if window:window.close()
        v.main_window=None;v.plotter.close();v.cube_store.close()


@pytest.mark.parametrize("kind,method",[("files","open_source_files_dialog"),("export","save_image")])
def test_file_and_export_actions_dismiss_before_modal_callback(kind,method):
    from PyQt5.QtWidgets import QPushButton
    v=h.make_viewer([h.make_cube(n=16)])
    window=None
    try:
        with mock.patch.object(v,method) as action:
            window,panel,anchor=setup_panel(v,getattr(v,f"_build_{kind}_content"))
            def check():
                assert not panel.isVisible()
                assert not anchor.isChecked()
            action.side_effect=check
            panel.findChildren(QPushButton)[0].click()
            action.assert_called_once_with()
    finally:
        if window:window.close()
        v.main_window=None;v.plotter.close();v.cube_store.close()


def test_hidden_analysis_actions_are_not_shown():
    from PyQt5.QtWidgets import QPushButton
    v=h.make_viewer([h.make_cube(n=16)])
    window=None
    try:
        window,panel,anchor=setup_panel(v,v._build_analysis_content)
        shown=[b.text() for b in panel.findChildren(QPushButton) if b.isVisible()]
        assert shown==["Difference Density Map…",
                       "Cube Operations…","2D Contour Viewer…","Radial Density Profile…"]
        hidden={b.text() for b in panel.findChildren(QPushButton) if not b.isVisible()}
        assert hidden==set(v.HIDDEN_ANALYSIS_ACTIONS)
    finally:
        if window:window.close()
        v.main_window=None;v.plotter.close();v.cube_store.close()
