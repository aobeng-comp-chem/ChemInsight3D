"""Real Qt workflows for all six analysis tabs and the viewer integration."""
import os
import types
from unittest import mock
import numpy as np
import pytest
import viewer_harness as h

pytestmark = pytest.mark.skipif(h.SKIP_REASON is not None, reason=h.SKIP_REASON or "")
SOURCE = os.path.join(h.REPO,"test_files","closed-shell","gaussian","feco5-hf.fchk")


def wait(dialog):
    from PyQt5.QtWidgets import QApplication
    assert dialog._worker.wait(30000)
    for _ in range(5):
        QApplication.processEvents()
    assert not dialog.errors, dialog.errors


def dialog_with_cubes():
    from scientific_analysis_dialog import ScientificAnalysisDialog
    c = h.make_cube(n=24)
    density = dict(c,data=c["data"]**2*.02,iso_weight="density")
    v=h.make_viewer([density,dict(density,data=density["data"]*.7),dict(c,iso_weight="orbital")])
    d=ScientificAnalysisDialog(v)
    d.errors=[]
    d._error=lambda message:d.errors.append(message)
    return v,d


def test_cube_workflows_and_full_nci_selection(tmp_path):
    from PyQt5.QtWidgets import QApplication
    v,d=dialog_with_cubes()
    try:
        assert d.tabs.count()==6
        d.diff_b.setCurrentIndex(1)
        d.compute_difference();wait(d)
        assert d.pages[2].table.rowCount()>0
        assert d._difference_result["gain"]>0
        d.compute_diagnostics();wait(d)
        assert len(d.pages[2].rows)==2
        d.match_cube_a.setCurrentIndex(2);d.match_cube_b.setCurrentIndex(2)
        d.compute_grid_matching();wait(d)
        assert d.pages[3].rows[0][1]==pytest.approx(1)
        d.compute_bond_profile();wait(d)
        assert len(d.pages[5].rows)==600
        d.compute_spherical_profile();wait(d)
        assert len(d.pages[5].rows)==160
        d.compute_nci();wait(d)
        assert d._nci_result is not None
        d._select_nci(types.SimpleNamespace(xdata=-1.,ydata=0.),types.SimpleNamespace(xdata=1.,ydata=100.))
        assert len(d._nci_selected)==len(d._nci_result["indices"])
        assert "analysis-selected-points" in v.plotter.actors
        path=tmp_path/"nci.csv"
        with mock.patch("scientific_analysis_dialog.QFileDialog.getSaveFileName",return_value=(str(path),"CSV")):
            d.export_nci();wait(d)
        assert len(path.read_text().splitlines())==len(d._nci_selected)+1
        d.add_nci_surfaces()
        assert len(v.cubes)==5
        assert v.cubes[-2]["surface_map"]["source"]==v.cubes[-1]["id"]
        d.add_difference()
        assert v.cubes[-1]["unsaved"]
        d.show();QApplication.processEvents()
        d.tabs.setCurrentIndex(4)
        d.grab().save(str(tmp_path/"nci_dialog.png"))
    finally:
        d.close();v.plotter.close();v.cube_store.close()


@pytest.mark.skipif(not os.path.isfile(SOURCE),reason="Source fixture unavailable")
def test_fragment_charge_matching_and_colours(tmp_path):
    from scientific_analysis_dialog import ScientificAnalysisDialog
    from PyQt5.QtWidgets import QApplication
    v=h.make_viewer([h.feco5_homo_cube()])
    d=ScientificAnalysisDialog(v);d.errors=[];d._error=lambda message:d.errors.append(message)
    try:
        d.source.setText(SOURCE);d.match_source.setText(SOURCE)
        d.fragments.setPlainText("Iron: 1\nAxial CO: 2-3,10-11\nEquatorial CO: 4-9")
        d.compute_fragments();wait(d)
        assert len(d._fragment_result["names"])==3
        assert d.pages[0].table.rowCount()>0
        d.filter_fragment.setCurrentIndex(1);d.filter_cutoff.setValue(50)
        assert len(d.pages[0].rows)>0
        d.compute_charges();wait(d)
        assert d._charge_result["charge"].sum()==pytest.approx(0,abs=1e-5)
        d.colour_atoms("charge")
        assert v._analysis_atom_colors["cube_id"]==v.cubes[0]["id"]
        d.clear_highlights();assert v._analysis_atom_colors is None
        d.compute_matching();wait(d)
        assert all(row[2]==pytest.approx(1) for row in d.pages[3].rows)
        path=tmp_path/"fragments.csv"
        with mock.patch("scientific_analysis_dialog.QFileDialog.getSaveFileName",return_value=(str(path),"CSV")):
            d.pages[0].export_csv()
        assert "Iron (%)" in path.read_text()
        image=tmp_path/"fragments_plot.png"
        before=d.pages[0].figure.get_size_inches().copy()
        with mock.patch("scientific_analysis_dialog.QFileDialog.getSaveFileName",return_value=(str(image),"PNG")):
            d.pages[0].export_plot()
        assert image.exists()
        np.testing.assert_allclose(d.pages[0].figure.get_size_inches(),before)
        d.show();QApplication.processEvents()
        d.pages[0].canvas.draw();d.grab().save(str(tmp_path/"fragments_dialog.png"))
    finally:
        d.close();v.plotter.close();v.cube_store.close()


def test_viewer_opens_each_tab_and_persists_fragment_definition():
    v=h.make_viewer([h.make_cube(n=16)])
    try:
        for i in range(6):
            v.open_scientific_analysis(i)
            assert v._scientific_analysis_dialog.tabs.currentIndex()==i
        d=v._scientific_analysis_dialog
        d.fragments.setPlainText("Oxygen: 1")
        assert v._analysis_fragment_text=="Oxygen: 1"
        v._apply_session_settings({"analysis_fragments":"Hydrogens: 2-3"})
        assert v._analysis_fragment_text=="Hydrogens: 2-3"
        d.close()
    finally:
        v.plotter.close();v.cube_store.close()
