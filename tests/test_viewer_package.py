"""A staged source tree must start using the reorganized application packages."""
import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_isolated_source_stage_imports_all_packages_and_cli(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    for source in repo.glob("*.py"):
        shutil.copy2(source, tmp_path / source.name)
    packages = ("viewer", "analysis", "dialogs", "rendering", "exports")
    for package in packages:
        shutil.copytree(repo / package, tmp_path / package, ignore=shutil.ignore_patterns("__pycache__"))
    assert not (tmp_path / "scientific_analysis.py").exists()
    assert not (tmp_path / "bond_orders.py").exists()
    assert not (tmp_path / "density_analysis.py").exists()
    assert not (tmp_path / "esp.py").exists()
    assert not (tmp_path / "nci.py").exists()
    assert not (tmp_path / "nao.py").exists()
    assert not (tmp_path / "energy_levels.py").exists()
    assert not (tmp_path / "isosurface_fraction.py").exists()
    assert not (tmp_path / "analysis_dialogs.py").exists()
    assert not (tmp_path / "scientific_analysis_dialog.py").exists()
    assert not (tmp_path / "bond_order_dialog.py").exists()
    assert not (tmp_path / "energy_diagram_dialog.py").exists()
    assert not (tmp_path / "orbital_pickers.py").exists()
    assert not (tmp_path / "appearance.py").exists()
    assert not (tmp_path / "rendering_style.py").exists()
    assert not (tmp_path / "mesh_rendering.py").exists()
    assert not (tmp_path / "camera_utils.py").exists()
    assert not (tmp_path / "contour_plot.py").exists()
    assert not (tmp_path / "offscreen_export.py").exists()
    assert not (tmp_path / "animation_export.py").exists()
    assert not (tmp_path / "model_export.py").exists()
    assert not list(tmp_path.glob("viewer_*.py"))
    modules = [package + "." + p.stem for package in packages
               for p in (tmp_path / package).glob("*.py") if p.stem != "__init__"]
    code = """
import importlib
from pathlib import Path
import sys
import ChemInsight3D as ci
for name in sys.argv[1:]:
    module = importlib.import_module(name)
    assert Path(module.__file__).resolve().parent == Path.cwd() / name.split('.')[0]
assert ci.MultiCubeVisualizer.__module__ == 'ChemInsight3D'
try:
    ci.main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError('CLI help must exit')
"""
    env = dict(os.environ, PYTHONPATH="", QT_QPA_PLATFORM="offscreen")
    result = subprocess.run([sys.executable, "-c", code, *modules], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage: ChemInsight3D" in result.stdout
