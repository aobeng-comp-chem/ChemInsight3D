# ChemInsight3D

ChemInsight3D is a Python program for visualizing molecular orbitals and electron density in 3D. It reads wavefunctions from Gaussian (`.fchk`/`.fck`), Molden (`.molden`) and NBO (`.47`/`.31` with a key file) output. From them it computes orbital and density grids (cube data), localizes orbitals (Pipek–Mezey or Boys), and displays the results. It also computes bond orders, the electrostatic potential and non-covalent interaction surfaces, shows orbital energy diagrams, and opens existing `.cube` files.

<p align="center">
  <img src="https://github.com/user-attachments/assets/0970f44e-97db-4f8a-8bd7-888bd0eac06f" width="820"
       alt="ChemInsight3D main window showing a localized orbital of Fe(CO)5 with its atomic population breakdown">
</p>
<p align="center"><em>Main window: NLMO 22 of Fe(CO)<sub>5</sub> from <code>test_files/closed-shell/cfour/MOLDEN.47</code>, isovalue 0.035, with its AO-basis population.</em></p>

<table>
  <tr>
    <td width="50%"><img src="https://github.com/user-attachments/assets/e84b2075-001c-487a-b35d-b16559dfcf99" alt="Contour plot of NLMO 22 in the XZ plane"></td>
    <td width="50%"><img src="https://github.com/user-attachments/assets/1f2f0229-1f17-4122-9864-302422375703" alt="Axial probability profile of NLMO 22 along the Fe z axis"></td>
  </tr>
  <tr>
    <td><em>Contour slice of the same orbital in the XZ plane, exported from the contour viewer.</em></td>
    <td><em>Axial profile of ψ² along the z axis through Fe, exported from the radial profile viewer.</em></td>
  </tr>
</table>

## Download

Ready-to-run bundles are attached to each [release](https://github.com/aobeng-comp-chem/ChemInsight3D/releases). They contain their own Python and every package, so nothing else needs to be installed.

**Windows (64-bit):** download `ChemInsight3D-windows.zip`, unzip it, and run `ChemInsight3D\ChemInsight3D.exe`.

**Linux x86-64 (including WSL):** download `ChemInsight3D-linux-x86_64.tar.gz` and extract it on Linux with `tar`:

```bash
tar xzf ChemInsight3D-linux-x86_64.tar.gz -C ~
~/ChemInsight3D/ChemInsight3D
```

Do not extract the Linux archive with a Windows tool (Explorer, 7-Zip, WinRAR), even when you plan to run it from WSL. From WSL, extract it onto the Linux file system (for example `~`) rather than `/mnt/c`; it also starts faster there.

## Code overview

| Module | Purpose |
|---|---|
| `ChemInsight3D.py` | Application state and program entry point |
| `viewer/` | PyQt5/PyVista interface: scene, camera, appearance, lighting, measurements, analysis, files, exports, sessions and panels |
| `dialogs/orbitals.py` | Orbital-picker dialogs for the three source formats and the threads that compute their cubes |
| `analysis/quantitative.py`, `dialogs/scientific.py` | Quantitative analysis calculations and six analysis tabs |
| `dialogs/analysis.py` | 2D contour, radial density and basis/coefficient table windows |
| `rendering/contour.py` | Contour levels (±base·2ⁿ or linear), slice choice and metal/ligand bond sticks for the 2D contour window |
| `source_details.py` | Orbital metadata attached to computed cubes, and population analysis |
| `ui_common.py`, `elements.py` | Shared Qt helpers; element symbols, radii and colours |
| `fchk_read.py`, `read_molden.py`, `nbo_read.py` | File readers. All three return the same basis, geometry and orbital data structures |
| `localization_io.py` | Pipek–Mezey localization, Fock matrices and occupations |
| `localization_methods.py` | Boys localization and the dipole integrals it needs |
| `analysis/density.py` | Total, alpha, beta and spin density grids |
| `analysis/bond_orders.py`, `dialogs/bond_orders.py` | Bond indices (the definitions of nbotools): Mayer, Wiberg and Nalewajski–Mrozek in the AO basis, in NAOs built from the density, and for NBO sources in NBO's NAO, NHO, PNAO and PNHO bases |
| `analysis/nao.py` | Natural atomic orbitals from the density and overlap (Reed–Weinstock–Weinhold procedure), so fchk and Molden sources get an NAO basis |
| `analysis/esp.py` | Electrostatic potential (McMurchie–Davidson integrals; the C++ extension evaluates them) |
| `analysis/nci.py` | Non-covalent interaction (NCI) surfaces from a density cube |
| `analysis/energy_levels.py`, `dialogs/energy_diagram.py` | Orbital energy diagram and density of states |
| `analysis/isosurface_fraction.py` | The share of the orbital or density the isosurface encloses |
| `exports/animation.py`, `exports/model.py` | MP4/GIF animations; glTF, OBJ, PLY and STL models |
| `grid_utils.py` | Builds cube grids and evaluates orbitals on them |
| `overlap_matrix.py` | AO overlap matrix |
| `angular_funct.py`, `bas_dict.py` | Angular parts of spherical Gaussian basis functions |
| `source_cache.py` | Caches parsed file data until the file changes |
| `path_utils.py` | Converts between Windows and WSL paths |
| `rebuild_file47.py`, `check_basis_ordering.py` | Tools for NBO `.47` files |
| `*.cpp`, `build_native_extensions.py` | Optional C++ extensions and their build script |
| `tests/` | Test suite |

For a detailed release-versus-current capability comparison, see [FUNCTIONALITIES.md](FUNCTIONALITIES.md).

Related modules are grouped by responsibility. Scientific readers, localization,
storage and native-extension wrappers remain at the root in this step.

| Package | Responsibility |
|---|---|
| `viewer/` | Main-window workflows and scene interaction |
| `analysis/` | Density, ESP, NCI, populations, bond indices and quantitative calculations |
| `dialogs/` | Orbital pickers and analysis result windows |
| `rendering/` | Appearance, materials, camera and contour/mesh helpers |
| `exports/` | Offscreen images, animations and 3D model writers |

The viewer interface modules are grouped in a Python package:

```text
ChemInsight3D.py          Application entry point
viewer/
    __init__.py
    scene.py             Geometry, surfaces and scene updates
    camera.py            View orientation and framing
    appearance.py        Appearance controls
    lighting.py          Lighting controls
    measure.py           Atom selection and measurements
    analysis.py          Analysis workflows
    source_analysis.py   Populations and bond-index workflows
    files.py             Input and cube saving
    export.py            Images, animations and models
    sessions.py          Session persistence
    panels.py            Toolbar and side panels
    common.py            Shared viewer geometry helpers/constants
```

Run the application from the project root as before. The source readers, basis definitions and
native-extension wrappers retain their existing locations; basis ordering is unchanged. Both
bundle builders stage all five packages alongside the entry point.

## Quantitative analysis

The visible **Analysis** menu contains difference-density maps, cube operations,
2D contours and axial radial profiles. Six additional quantitative tools and
NCI Analysis remain implemented but are intentionally hidden pending extensive
testing. The Energy Diagram, Encloses as selector and manual surface-mapping
button are also hidden. Existing automated tests do not establish complete
scientific validation of these tools.

See [FUNCTIONALITIES.md](FUNCTIONALITIES.md) for the current visibility matrix,
and [analysis methods and provenance](ANALYSIS_METHODS.md) for formulas, units,
limitations and the basis-order preservation contract.

## Dependencies

The program is developed on Linux/WSL with Python 3.10.

- **Required:** `numpy`, `scipy`, `pandas`, `PyQt5`, `pyvista`, `pyvistaqt`, `vtk`, `matplotlib`, `pillow`
- **For MP4 export:** `imageio-ffmpeg`, which ships its own ffmpeg (GIF export works without it). The standalone bundles include it.
- **To build the C++ extensions:** `pybind11`, plus a C++17 compiler with OpenMP (for example `g++`)
- **To run the tests:** `pytest`

`requirements.txt` pins the exact version of every package, so later releases cannot change how the program behaves. Install into a fresh virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Building the C++ extensions (optional)

The C++ extensions speed up overlap integrals, grid evaluation, localization and the electrostatic potential. Without them the program falls back to slower Python code.

```bash
sudo apt install build-essential   # Ubuntu: installs the compiler
python3 build_native_extensions.py
```

On Windows the script uses the MSVC compiler, which it finds automatically. Install the Visual Studio Build Tools with the C++ workload first:

```powershell
winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
python build_native_extensions.py
```

Rebuild with the same Python interpreter you use to run the program. These environment variables change the build:

- `CXX`: the compiler to use.
- `NO_OPENMP=1`: build without OpenMP.
- `NO_MARCH_NATIVE=1`: do not optimize for the CPU of this machine.

To check that the extensions load, run `python3 ChemInsight3D.py --self-check`.

## Standalone bundle

`build_bundle.sh` uses PyInstaller to build a folder containing its own Python, every package at the version in `requirements.txt`, and portable builds of the C++ extensions. Nothing installed on the target machine is used, so package updates cannot break it.

```bash
./build_bundle.sh                               # uses python3 (must be Python 3.10)
PYTHON=~/anaconda3/bin/python ./build_bundle.sh # or choose the Python to build with
```

The result is `build_dist/ChemInsight3D/` (about 1.1 GB). Copy the whole folder to another machine and run:

```bash
build_dist/ChemInsight3D/ChemInsight3D               # open the viewer
build_dist/ChemInsight3D/ChemInsight3D a.cube        # open cube files at startup
build_dist/ChemInsight3D/ChemInsight3D --self-check  # check that the C++ extensions load
```

The bundle runs on Linux x86-64 (including WSL) with a graphical desktop. It contains symbolic links, so copy it with Linux tools (`cp -a`, `rsync -a`, or a `tar` archive), not through Windows.

**Windows bundle:** `build_bundle.ps1` does the same on Windows. It needs Python 3.12 from python.org and the Visual Studio Build Tools (see above). Run it from PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File build_bundle.ps1        # build
powershell -ExecutionPolicy Bypass -File build_bundle.ps1 -Zip   # build and zip
```

The result is `%LOCALAPPDATA%\ChemInsight3D-build\dist\ChemInsight3D\ChemInsight3D.exe`, with `ChemInsight3D-windows.zip` beside it when `-Zip` is given. Copy the whole `ChemInsight3D` folder, or the zip, to another 64-bit Windows machine and run `ChemInsight3D.exe`. Use `-WorkDir` to build somewhere else.

## How to run

**Viewer:**

```bash
python3 ChemInsight3D.py                 # open an empty window
python3 ChemInsight3D.py a.cube b.cube   # open cube files at startup
python3 ChemInsight3D.py mol.fchk        # choose Gaussian orbitals to compute
python3 ChemInsight3D.py mol.molden      # choose Molden orbitals to compute
python3 ChemInsight3D.py mol.47 mol.40   # choose NBO orbitals using this key file
```

Wavefunction arguments open the usual orbital picker after the window appears; choose the orbitals and grid settings there. `.fck` and `.31` basis files are also supported. With an NBO basis file alone, the program asks you to select a sibling key file. Quote paths containing spaces. You can also open these sources from inside the program.

For automatic NBO key-file discovery, keep the key files next to the basis file with the same base name, for example `mol.47` with `mol.33` and `mol.40`.

For Molden input, the file has to declare `[5D7F]` or `[9G]` if it uses spherical functions.

### Blank 3D viewport on another PC

If menus are visible but the scene is blank, try the compatibility renderer:

```bash
python3 ChemInsight3D.py --safe-render molecule.cube --render-report graphics.json
```

With a newly built Windows bundle:

```powershell
.\ChemInsight3D.exe --safe-render molecule.cube --render-report graphics.json
```

Compatibility mode uses standard Cartesian grid lines and disables FXAA, depth
peeling and weighted order-independent transparency. Lines and overlapping
transparent surfaces may look less smooth or have approximate blending. Scalar
values, isosurfaces, atom order and basis ordering are unchanged. The mode stays
active when loading sessions and exporting figures; it is a startup choice,
not a saved scientific-data setting.

Normal rendering now explicitly requests alpha planes and disables framebuffer
multisampling, as required by VTK's depth-peeling path. The report is written
from the actual application's render window after it appears and includes the
OpenGL vendor/renderer/version information and active rendering flags. It does
not contain orbital coefficients or cube data. To compare modes, omit
`--safe-render` and write a second report.

If compatibility mode is also blank, send the graphics report, operating system,
and whether this is a source run or standalone bundle. Compatibility mode still
needs a working VTK-compatible OpenGL context; it cannot replace missing graphics
drivers. Existing downloaded bundles need rebuilding to include these changes.

**Command-line tools:**

```bash
# Check orbitals and run localization on a source file
python3 localization_io.py mol.fchk
python3 localization_io.py mol.47 --key mol.40 --space occupied_valence
python3 localization_io.py mol.molden --space range --range 49-60 --use-native

# NBO .47 utilities
python3 rebuild_file47.py input.47 output.47
python3 check_basis_ordering.py mol.47
```

Run `python3 localization_io.py --help` for all options.

**Tests:**

```bash
python3 -m pytest -q tests
```

The Fe(CO)₅ regression tests in `tests/test_feco5_regression.py` read these files, and are skipped when the files are missing:

- `test_files/closed-shell/gaussian/feco5-hf.fchk`
- `test_files/closed-shell/cfour/MOLDEN_new.molden`
- `test_files/closed-shell/cfour/MOLDEN.47`
- `test_files/closed-shell/cfour/MOLDEN.40`


## Gallery

<details>
<summary>All views for the Fe(CO)<sub>5</sub> test case (click to expand)</summary>

<img src="https://github.com/user-attachments/assets/90fe36a4-acf6-4ae7-8207-d83cbf621c01" alt="Sixteen ChemInsight3D views of Fe(CO)5: 3D orbital, appearance controls, Mayer bond orders, basis and coefficient tables, contour and radial viewers, and exported plots">

<em>Application views and exports for <code>MOLDEN.47</code>, 200-point grid. Every panel is a program view or a plot exported from its dialogs.</em>
</details>

## Author

ChemInsight3D is written and maintained by **Augustine Obeng** ([@aobeng-comp-chem](https://github.com/aobeng-comp-chem)), Department of Chemistry, University at Buffalo, The State University of New York. ORCID: [0009-0005-6794-2259](https://orcid.org/0009-0005-6794-2259).

For questions, bug reports or suggestions, open an [issue](https://github.com/aobeng-comp-chem/ChemInsight3D/issues) or email aobeng370@gmail.com.

## License

Copyright (C) 2026 Augustine Obeng

ChemInsight3D is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License, version 3 or (at your option) any later version. It is distributed in the hope that it will be useful, but without any warranty. See [LICENSE](LICENSE) for the full terms.
