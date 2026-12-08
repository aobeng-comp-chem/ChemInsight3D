"""Command-line sources reach the existing orbital pickers, not the cube reader."""
from pathlib import Path
from unittest.mock import Mock

import pytest
import ChemInsight3D as ci
from viewer import files as viewer_files


@pytest.mark.parametrize("names,kind", [
    ([], None), (["a.cube", "b.CUBE"], None),
    (["mol.fchk"], "fchk"), (["mol.FCK"], "fchk"),
    (["mol.molden"], "molden"), (["mol.47"], "nbo"),
    (["mol.31"], "nbo"), (["mol.47", "mol.40"], "nbo"),
    (["mol.47", "mol.keyfile"], "nbo"), (["mol.47", "mol.31"], "nbo"),
])
def test_supported_startup_forms(tmp_path, monkeypatch, names, kind):
    monkeypatch.chdir(tmp_path)
    for name in names:
        Path(name).touch()
    args = ci._parse_startup_args(names)
    paths = [str(tmp_path / name) for name in names]
    if kind is None:
        assert args.cube_files == paths
        assert args.startup_source is None
    else:
        assert args.cube_files == []
        assert args.startup_source == (paths[0], kind, paths[1] if len(paths) == 2 else None)


@pytest.mark.parametrize("names", [
    ["missing.fchk"], ["a.txt"], ["a.fchk", "b.molden"],
    ["a.cube", "b.fchk"], ["a.47", "b.47"], ["a.40"],
    ["a.47", "a.40", "a.33"],
])
def test_invalid_inputs_fail_before_viewer_creation(tmp_path, monkeypatch, names, capsys):
    for name in names:
        if not name.startswith("missing"):
            (tmp_path / name).touch()
    viewer = Mock()
    monkeypatch.setattr(ci, "MultiCubeVisualizer", viewer)
    with pytest.raises(SystemExit) as exc:
        ci.main([str(tmp_path / name) for name in names])
    assert exc.value.code == 2
    viewer.assert_not_called()
    assert "error:" in capsys.readouterr().err


def test_main_keeps_wavefunction_paths_out_of_cube_constructor(tmp_path, monkeypatch):
    source = tmp_path / "molecule with spaces.fchk"
    source.touch()
    viewer = Mock()
    monkeypatch.setattr(ci, "MultiCubeVisualizer", viewer)
    assert ci.main([str(source)]) == 0
    viewer.assert_called_once_with([])
    viewer.return_value.visualize.assert_called_once_with(
        startup_source=(str(source), "fchk", None))


def test_self_check_does_not_launch_gui(monkeypatch):
    viewer = Mock()
    monkeypatch.setattr(ci, "MultiCubeVisualizer", viewer)
    monkeypatch.setattr(ci, "_self_check", lambda: 7)
    assert ci.main(["--self-check"]) == 7
    viewer.assert_not_called()


@pytest.mark.parametrize("kind,key,dialog_name", [
    ("fchk", None, "_FchkOrbitalPickerDialog"),
    ("molden", None, "_MoldenOrbitalPickerDialog"),
    ("nbo", None, "_KeyFilePickerDialog"),
    ("nbo", "/input/mol.40", "_OrbitalPickerDialog"),
])
def test_picker_dispatch_and_result_connection(monkeypatch, kind, key, dialog_name):
    viewer = Mock(main_window=None)
    factory = Mock()
    monkeypatch.setattr(viewer_files, dialog_name, factory)
    monkeypatch.setattr(viewer_files._DialogCenterFilter, "center", Mock())
    viewer_files.FilesMixin._open_source_picker(viewer, "/input/mol", kind, key)
    expected = ("/input/mol", key, None) if key else ("/input/mol", None)
    factory.assert_called_once_with(*expected)
    factory.return_value.cubes_ready.connect.assert_called_once_with(viewer._load_computed_cubes)
    factory.return_value.exec_.assert_called_once_with()


def test_startup_import_error_is_reported_in_window(monkeypatch):
    viewer = Mock(main_window=None)
    viewer._open_source_picker.side_effect = ValueError("Malformed source")
    warning = Mock()
    monkeypatch.setattr(viewer_files.QMessageBox, "warning", warning)
    viewer_files.FilesMixin._load_startup_source(viewer, "/input/mol.fchk", "fchk")
    assert "Malformed source" in warning.call_args.args[2]
    viewer._remember_recent.assert_not_called()


@pytest.mark.parametrize("relative,kind,key", [
    ("gaussian/feco5-hf.fchk", "fchk", None),
    ("cfour/MOLDEN_new.molden", "molden", None),
    ("cfour/MOLDEN.47", "nbo", "cfour/MOLDEN.40"),
])
def test_real_startup_picker_loads_orbitals(monkeypatch, relative, kind, key):
    # Keep parsing real; dismiss the modal dialog after checking its contents.
    from PyQt5.QtWidgets import QApplication
    from dialogs.orbitals import _OrbitalPickerBase
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    root = Path(__file__).resolve().parents[1] / "test_files" / "closed-shell"
    source = str(root / relative)
    key_path = str(root / key) if key else None
    seen = []

    def inspect(dialog):
        assert dialog.nbas > 0
        if key_path:
            assert dialog.basis_path == source
            assert dialog.key_path == key_path
        seen.append(dialog.nbas)
        return 0

    monkeypatch.setattr(_OrbitalPickerBase, "exec_", inspect)
    monkeypatch.setattr(viewer_files._DialogCenterFilter, "center", lambda dlg: None)
    viewer = ci.MultiCubeVisualizer()
    try:
        args = ci._parse_startup_args([source] + ([key_path] if key_path else []))
        viewer._load_startup_source(*args.startup_source)
        assert seen
        assert viewer.recent_files == [source]
    finally:
        viewer.cube_store.close()


def test_safe_render_and_report_options_reach_the_viewer(tmp_path, monkeypatch):
    viewer = Mock()
    monkeypatch.setattr(ci, "MultiCubeVisualizer", viewer)
    report = str(tmp_path / "graphics.json")
    assert ci.main(["--safe-render", "--render-report", report]) == 0
    assert viewer.return_value.safe_render is True
    assert viewer.return_value.render_report_path == report
    viewer.return_value.visualize.assert_called_once_with(startup_source=None)
