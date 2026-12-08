# ChemInsight3D functionality inventory

Release and current-source comparison. Reviewed **27 November 2026**.

## 1. Scope and version definitions

This inventory covers accessible application features and supporting tools. Features in the current source are not automatically present in downloaded release binaries.

| Snapshot | Reference | Meaning |
|---|---|---|
| Release | Local tag `v1.0.0`, commit `c231b176fe799ee70692064a6738d43a17ee4313` | Tagged source used for this comparison; release binaries were not independently audited. |
| Current | Commit `b5b7f05` plus local working-tree changes | Includes command-line source loading, adjustable mesh width, bond-label selection and intentionally hidden advanced controls present during review. |

Evidence: tagged source, current implementation and interface wiring, existing tests, [README](README.md), and [analysis methods](ANALYSIS_METHODS.md). This is a source-based inventory, not a claim that every feature has passed a fresh runtime test. The local tag establishes the release baseline; no claim is made about newer remote releases.

**Legend:** Available = accessible in that snapshot; Expanded = existing feature with additional behavior; Added = current-source addition; Legacy only = removed/replaced; Hidden / pending validation = implemented but intentionally hidden because extensive validation is incomplete; Not exposed = dormant code, not an accessible feature.

### Current interface availability

Several advanced tools are **intentionally hidden pending extensive testing**. Their implementations and automated tests remain in the repository. Existing tests do not establish sufficient scientific validation to expose these tools in the normal interface.

| Interface area | Visible now | Hidden pending validation |
|---|---|---|
| Analysis menu | Difference Density Map, Cube Operations, 2D Contour Viewer, Radial Density Profile | All six quantitative tools listed in section 6, plus direct NCI Analysis |
| Orbital picker | Orbital selection, density and localization controls | Energy Diagram button |
| Source-information side panel | Metadata, basis/coefficient tables, Bond Orders | Encloses as selector; Colour Surface by Cube button |
| Appearance | Mesh overlay toggle and Mesh line width slider | None |

Hidden tools are documented below as implementation inventory, not as currently available menu workflows. They have not been deleted. Their current visibility is controlled by `HIDDEN_ANALYSIS_ACTIONS` in `viewer/analysis.py` and explicit widget visibility calls in `dialogs/orbitals.py` and `viewer/panels.py`. Re-enabling them requires a code change and appropriate validation; there is no user-facing experimental-feature switch.

## 2. Comparison matrix

| Capability | v1.0.0 release | Current code |
|---|---|---|
| Existing cube visualization and multiple loaded cubes | Available | Available |
| GUI import of FCHK/FCK, Molden and NBO sources | Available | Available |
| Canonical orbital selection, spin selection and grid generation | Available | Available |
| Total, alpha, beta and spin densities | Available | Available |
| Pipek-Mezey localization | Available | Expanded: localize first, then select grids |
| Boys localization | Absent | Added |
| Localized-orbital selection by atom character | Absent | Added |
| Interactive orbital energy diagram and DOS | Absent | Hidden / pending validation |
| Four molecular representations | Available | Available; reorganized controls |
| Phase isosurfaces, colours, opacity and mesh overlay | Available | Expanded |
| Uniform Cartesian surface grid and fine antialiased strokes | Older meridian/parallel overlay | Added; live width slider and session persistence |
| Optional closure of boundary-truncated lobes | No dedicated control | Added |
| Camera presets and molecule framing | Available | Expanded: Fit View and full camera-state handling |
| Adjustable lighting panel | Absent | Added |
| Ambient occlusion / SSAO toggle | Available | Legacy only |
| Atom labels and orbital population overlay | Available | Expanded source/basis handling |
| Distances, angles and dihedrals | Available | Available |
| Metadata and basis/coefficient tables | Available | Expanded metadata and field interpretation |
| Fraction enclosed by an isovalue | Absent | Calculation retained; manual field selector hidden |
| Difference maps and cube arithmetic | Available | Expanded spatial compatibility checks |
| Multi-cube 2D contour slices | Available | Expanded contour/presentation controls |
| Axial radial-profile window | Available | Available |
| Fragment character and projected DOS | Absent | Hidden / pending validation |
| Full-density atomic/fragment charges and spin | No dedicated tool | Hidden / pending validation |
| Quantitative density redistribution and grid diagnostics | Absent | Hidden / pending validation |
| AO and real-space orbital matching | Absent | Hidden / pending validation |
| NCI surfaces and signed-density colouring | Absent | Hidden / pending validation |
| Interactive NCI scatter linked to 3D selection | Absent | Hidden / pending validation |
| Bond-line and spherical-average profiles | Absent | Hidden / pending validation |
| Mayer, Wiberg and Nalewajski-Mrozek bond indices | Absent | Added |
| Electrostatic potential on density surfaces | Absent | Added |
| Colour a surface using another cube | Absent | Hidden / pending validation |
| PNG/PDF/SVG scene export | Available | Expanded capture/framing safeguards |
| PNG cube sequence | Available | Expanded consistent framing |
| MP4/GIF cube-list animation export | Absent | Added |
| glTF/OBJ/PLY/STL scene export | Absent | Added |
| Save generated grids as cubes | Available | Available |
| JSON sessions | File references and display settings | Expanded: versioned computed-grid assets |
| Disk-backed grid cache | Absent | Added |
| Keep/replace previous results; unsaved-result warnings | Computed results replaced automatically | Added explicit choices and safeguards |
| Background cube-file parsing | Not the current workflow | Added |
| CLI: empty window, cube files, help, self-check | Available | Available |
| CLI: FCHK/Molden or explicit NBO basis/key pair | Absent | Added in working tree |
| Linux/WSL and Windows bundle workflows | Available | Available; rebuild for new features |
| Split viewport | Not exposed; toolbar entry commented out | No supported current interface |

## 3. Input and orbital computation

### 3.1 Formats and prerequisites

| Input | Purpose | Requirements and boundaries |
|---|---|---|
| `.cube` | Scalar grid, atoms and geometry | Opens directly. A cube alone does not provide the AO matrices/coefficient metadata required by source analyses. |
| `.fchk`, `.fck` | Gaussian formatted checkpoint | Uses the existing Gaussian reader for basis, geometry, orbitals, occupations and available density data. |
| `.molden` | Molden wavefunction | Spherical conventions must be declared correctly, including `[5D7F]` or `[9G]` where applicable. Metadata depends on the generating program. |
| `.47`, `.31` plus NBO key | NBO basis and orbital representation | Compatible basis/key data are required. A sibling `.47` and other source data may be needed for energies, density, localization and analysis. |
| Session `.json` | Restore viewer state | Current sessions may also reference a companion computed-grid assets directory. |

Both snapshots offer source browsing, recognized-format display, recent files, and source-specific orbital pickers. Multiple cubes can be opened together; the source-computation workflow handles one wavefunction source at a time.

General import of arbitrary chemistry output, Gaussian binary checkpoints, trajectories, or arbitrary multi-field/oblique cube variants is not claimed.

### 3.2 Canonical orbitals and densities

**Both snapshots:**

- Select individual orbitals, all orbitals, occupied orbitals or a 1-based range.
- Select alpha/beta spin where unrestricted source data are available.
- Inspect energies in Hartree, eV or kcal/mol and occupations where available.
- Configure grid quality and spatial extension before grid generation.
- Compute total density and applicable alpha, beta and spin densities.
- Run major computations in worker threads and load results into the cube list.
- Save computed scalar fields as `.cube` files.

**Current additions:** per-orbital progress reporting, reusable source/grid infrastructure, and an implemented interactive energy diagram linked to orbital selection. Its button is intentionally hidden pending extensive testing. The diagram shows available spin level sets, frontier levels and gap, near-degenerate groups, and Gaussian-broadened DOS with adjustable width and number of levels. Clicking a level toggles selection.

Natural-orbital occupation values stored in Molden energy fields must not be interpreted as physical orbital energies.

### 3.3 Localization

**Release:** Pipek-Mezey localization for occupied, automatically selected outer occupied/valence, virtual or explicitly ranged orbital subspaces; source-dependent spin selection and native acceleration with Python fallback.

**Current expansion:**

- Choose Pipek-Mezey or Boys localization.
- Localize before computing cube grids, avoiding grids for unneeded orbitals.
- Inspect localized energies, occupations where defined and atom-character summaries.
- Select localized orbitals by index/range or atom character.
- Preserve localized-orbital numbering in generated labels.
- Implementation support for compatible loaded groups in the hidden fragment and matching tools; these workflows remain pending validation.

Localization rotates orbital columns within a subspace. Energy-related presentation of localized orbitals is distinct from changing the source AO basis order.

## 4. Visualization, camera and interaction

### 4.1 Molecules and isosurfaces

Both versions provide Ball and Stick, Sticks, Tubes and Space Filling representations; element-dependent colours/radii; distance-based bond depiction; atom-size and bond-thickness controls; positive/negative isosurfaces; isovalue and opacity controls; phase palettes/custom colours; black/white backgrounds; atom labels; and an optional surface mesh.

The cube list supports selection and timed playback. Source/cube information and selected-atom highlights accompany the scene.

Current appearance controls add explicit phase swatches and swapping, appearance reset, grouped controls, and separation of interface theme from scene background. Orbital phase colours do not encode electric charge.

### 4.2 Current surface mesh

The current grid follows Cartesian cuts through the actual isosurface. Both phases share levels and one physical spacing derived from the widest combined extent; narrow directions receive fewer planes.

The visible grid uses the same surface triangles to avoid depth disagreements that caused broken strokes. Defaults are fine charcoal strokes: nominal width `0.65` display pixels, opacity `0.60`, colour `(0.18, 0.18, 0.18)`. Antialiasing and scaled export widths retain the intended appearance. The visible **Mesh line width** slider spans **0.20-3.00 pixels**, defaulting to **0.65**. It changes the existing shader width without rebuilding the surface. The control is disabled when the overlay is off. Width is saved/restored with sessions and reset by Restore Appearance Defaults. Colour and opacity remain code defaults rather than separate line-style controls.

Small lobes may receive few or no lines because planes span the combined bounds. The overlay does not change scalar data or lobe geometry.

**Close lobes at cube boundary** optionally pads a temporary contour grid with zeros. It closes a truncated surface visually; it does not recover missing wavefunction information.

### 4.3 Camera, lighting and menus

**Both:** interactive rotation/pan/zoom, orientation presets, molecule framing, light/dark interface themes and dropdown panels.

**Current:** orthographic viewing, Fit View, complete camera-state restoration including zoom/projection, clipping/overflow safeguards, and restoration of the live view after export. Action dropdowns close before opening their tool.

The Lighting panel offers presets, key azimuth/elevation/intensity, fill ratio, headlight, back/rim lights, camera-locked or scene-fixed lighting, and reset. Rendering manages materials, antialiasing and depth peeling for translucent layers. The release SSAO checkbox is not a current feature.

### 4.4 Measurements

Select two atoms for distance, three for an angle, or four for a dihedral. Both versions report selections, highlight atoms, draw measurement annotations and provide Clear Selection.

These are geometric measurements. Drawn bonds are geometry-based depictions, distinct from numerical bond indices.

## 5. Analysis retained from the release

### 5.1 Metadata, basis tables and orbital populations

Metadata includes grid dimensions/sampling, units, atoms/source and field statistics. Computed sources can expose basis functions, shell/contraction data, orbital coefficients and population results in tables. Current basis/coefficient tables use uniform backgrounds instead of alternating row shading.

The per-orbital population overlay reports atom contributions for the current orbital, with source/NBO-basis choices where available. It is distinct from full-density charges and spin populations.

Current code also reports isovalue enclosure: orbital probability uses `psi^2`; density interpretation uses the appropriate field weight. The **Encloses as** selector is intentionally hidden pending validation; automatic/internal interpretation remains implemented. Ambiguous imported cubes therefore require care. High enclosure does not establish grid convergence.

### 5.2 Difference maps and cube arithmetic

Both support `A + B`, `A - B`, `A * B`, `A / B`, scalar multiplication, and a dedicated `rho(A) - rho(B)` workflow. Results can be loaded and/or saved. Division guards near-zero denominators.

The release primarily checked dimensions. Current binary-grid operations also check origin/spacing; quantitative tools validate coordinate units. Equal array shape alone does not establish physical compatibility. General automatic grid resampling is not implied.

### 5.3 2D contour viewer

Both provide XY/XZ/YZ slices, slice-position and contour controls, overlays from multiple cubes, phase colours, atom/legend visibility and plot saving.

Current controls include geometric levels (`+/- base * 2^n`) or linear levels, per-cube presentation and projected bond-stick helpers. These are slices of existing fields.

### 5.4 Axial radial-profile window

The retained window samples X/Y/Z through a selected atom. Modes are `psi`, `psi^2` and `psi^2 * r^2`, with optional PCHIP smoothing, peak marking/threshold and plot export.

This is an axial profile, distinct from a spherical average or the newer atom-to-atom profile.

## 6. Current quantitative-analysis tools

**Status: implemented but intentionally hidden pending extensive testing.** The six Analysis menu entries are not shown in the current interface. The entry names below describe their retained wiring, not visible user actions.

The six tools share an analysis window, background calculations, CSV table export and PNG/PDF/SVG plot export. Source-dependent calculations require a compatible wavefunction, not just a displayed cube. Formulas and conventions are documented in [ANALYSIS_METHODS.md](ANALYSIS_METHODS.md).

### 6.1 Fragments and projected DOS

**Retained entry (hidden):** Analysis > Fragments / Projected DOS.

- Define disjoint groups using 1-based source atom indices, e.g. `Metal: 1`, `Ligand A: 2-5,8`.
- Place remaining atoms in an automatic unassigned group.
- Compute Mulliken, Lowdin or computed-NAO fragment contributions for canonical or compatible loaded orbital groups.
- Filter contributions, inspect a stacked chart for an orbital and export results.
- Plot Gaussian-broadened projected DOS with adjustable energy window/width when valid energies exist.
- Save fragment definitions with current sessions.

These percentages describe orbital character, not electron counts. Signed Mulliken contributions can be negative or exceed 100 percent.

### 6.2 Atomic charges and spin populations

**Retained entry (hidden):** Analysis > Atomic Charges / Spin.

- Use full alpha/beta density matrices for Mulliken, Lowdin or computed-NAO populations.
- Report electron populations, effective-nuclear-charge-based atomic charges and alpha-minus-beta spin populations.
- Sum values over defined fragments and export results.
- Temporarily colour matching geometry by charge/spin, with the scale reported.

Results depend on the partition. ECP core handling and inferred Molden core counts require care; no silent charge renormalization is promised.

### 6.3 Quantitative density and grid diagnostics

**Retained entry (hidden):** Analysis > Quantitative Density Analysis.

- Integrate compatible densities and their difference using volume quadrature.
- Report accumulation/depletion magnitudes and weighted spatial centres.
- Generate plane-integrated and cumulative redistribution profiles along X/Y/Z or an atom-to-atom direction.
- Add a difference cube to the viewer and save it.
- Diagnose orbital normalization (`integral psi^2`) or density/spin integrals.
- Compare against an optional expected integral; report grid spacing and boundary-layer weight.
- Compare loaded grids of the same state/field to assess convergence.

Boundary weight is not a certified error bound. Signed difference regions do not establish attachment/detachment matrices or a unique chemical charge-transfer decomposition.

### 6.4 Orbital matching

**Retained entry (hidden):** Analysis > Orbital Matching.

- AO mode compares compatible groups by normalized overlap in the same ordered basis and geometry.
- Find a one-to-one maximum-overlap assignment; report relative phases and unmatched orbitals.
- Inspect near-degenerate matched subspaces through principal overlaps.
- Real-space mode compares loaded orbital cubes, including different AO bases, using interpolation and quadrature.
- Optionally rigidly align corresponding atoms; report RMSD and grid coverage.

No atom permutation, reflection, source-basis reordering or coefficient mutation is performed. Finite grids/interpolation limit real-space accuracy.

### 6.5 Interactive NCI scatter

**Retained entry (hidden):** Analysis > NCI Scatter Plot.

- Compute reduced-density-gradient and density-Hessian descriptors from nonnegative total density.
- Adjust density cutoff and reduced-gradient limits.
- Plot `s` against `sign(lambda_2) * rho`.
- Select a scatter rectangle and highlight matching spatial points in 3D.
- Export complete eligible or selected-region data.
- Generate an NCI surface from the computed fields.

The scatter is sampled to at most 60,000 points. Selection evaluates all eligible grid points, with up to 10,000 displayed as highlights. NCI character is not interaction energy.

### 6.6 Bond-line and spherical profiles

**Retained entry (hidden):** Analysis > Bond / Spherical Profiles.

- Sample a straight line between atoms, with optional extension beyond endpoints.
- Set sampling resolution and plot field values against distance.
- Compute deterministic spherical angular averages around a selected atom.
- Report `4*pi*r^2*<f>`, cumulative integrals and angular coverage.
- Use `psi^2` for orbital probability or the corresponding density/spin field.

The straight line is not a QTAIM bond path. Truncation, incomplete angular coverage and interpolation affect profiles.

## 7. Other current scientific capabilities

### 7.1 Bond indices and numerical labels

**Entry:** Bond Orders button in the source-information side panel.

- Compute Mayer, Wiberg and Nalewajski-Mrozek indices and per-atom totals from source density/overlap data.
- Choose AO or computed NAO bases for supported sources.
- For NBO sources, choose available sibling atom-centred NAO, NHO, PNAO and PNHO key bases.
- Apply the method's required orthogonalization instead of assuming all bases are orthonormal.
- Filter bond tables by threshold and copy results as text.
- Label all drawn bonds or only checked table entries in 3D; ticking a bond switches to Checked bonds mode. Labels use plain text with transparent backgrounds.
- Reuse background/cached calculations when revisiting sources or switching methods.

The working-tree label-selection behavior is newer than the release. Density quality, basis, occupations and ECP treatment affect the indices. Geometrically drawn bonds do not imply a numerical bond-index threshold.

### 7.2 Electrostatic potential

**Entry:** Density options in the source orbital picker.

Compute molecular electrostatic potential and display it on a total-density isosurface, using nuclear/electronic source contributions and the existing integral machinery. Native acceleration is used where available; the computation follows the source worker workflow.

This is an electrostatic-potential map, not an automatic partial-charge fit or interaction-energy calculation.

### 7.3 General scalar surface mapping

**Status: hidden pending extensive testing.**

**Retained entry (hidden):** Colour Surface by Cube in the side panel.

Use one loaded cube for surface geometry and sample another scalar field onto it. Set the colour map/range and show a colour bar. Applications include density/ESP and reduced-gradient/signed-density maps.

Mapping changes display colours; it does not replace geometry data or modify orbitals.

### 7.4 Direct NCI surfaces

**Status: hidden pending extensive testing.**

**Retained entry (hidden):** Analysis > NCI Analysis.

Generate reduced-gradient and signed-density cubes from a suitable density. Load them, pin the reduced-gradient surface at isovalue `0.5` and colour it by `sign(lambda_2)*rho`. This complements the interactive scatter tool.

## 8. Output and sharing

| Output | Release | Current behavior and limits |
|---|---|---|
| `.cube` | Available | Save imported/derived/computed grids and track unsaved results. |
| Scene PNG | Available | Scaled captures; optional transparent background; interface overlays hidden. |
| Scene PDF/SVG | Available | Rendered raster scene embedded in a document, not editable vector 3D geometry. |
| PNG cube sequence | Available | One frame per cube; common orientation/scale; live selection/view restored. |
| MP4 | Absent | Cube-list animation with timing controls; needs ffmpeg via `imageio-ffmpeg`. |
| GIF | Absent | Cube-list animation; GIF palette/alpha limitations apply. |
| glTF / OBJ | Absent | Triangulated lobes, atoms and bonds; receiving applications vary in material/opacity support. Keep generated companion files together. |
| PLY | Absent | Triangulated geometry with vertex colours. |
| STL | Absent | Triangulated geometry without colour/material information. |
| Analysis CSV | No shared six-tool exporter | Implemented in hidden quantitative/NCI tools; pending validation. |
| Plot PNG/PDF/SVG | Earlier contour/profile exports | Hidden quantitative tools implement all three; visible legacy windows retain their own save choices. |
| Session JSON | Available | Version-2 sessions can include a computed-grid assets directory. |

Current model export uses angstrom coordinates and omits surface-grid overlays and labels. Mapped scalar colours are not guaranteed to survive model export: the writer exports its defined mesh parts and colours. Transparency support differs by format.

Animation export plays the loaded cube list; it is not molecular dynamics, trajectory interpolation or an automatic rotating-camera movie.

## 9. Persistence, performance and safeguards

### Release baseline

- JSON sessions store cube paths, selection, display settings and partial camera state.
- Generated grids can be saved explicitly as cubes.
- Parsed-source caching and optional native extensions reduce repeated work.
- Worker threads handle major orbital/density computations.

### Current expansion

- Disk-backed cube records with a limited resident-array cache.
- Background cube parsing/cache creation.
- Batched atom/bond geometry and debounced appearance/isovalue updates.
- Explicit keep/replace choice for previous computed results; quit warnings for unprotected computed cubes.
- Version-2 sessions preserve computed-grid assets/metadata, per-cube isovalues and surface mapping, appearance, render style, camera state and fragment definitions.
- Ordered session-file replacement and asset pruning protect previously saved sessions on write failure.
- Older release sessions can be restored; missing/unreadable entries are reported.
- Figure/sequence capture restores the live view, including failure paths.
- Calculation errors are reported; closing the shared analysis window during a running job is guarded.

A session is not a complete archive of every wavefunction dependency. Keep its JSON, assets directory, referenced cubes and source/key files when later analysis needs them. Old release readers cannot restore every current session feature or computed-grid asset.

## 10. Command-line functionality

Use the actual filename **`ChemInsight3D.py`**, including capitalization on Linux.

### Both snapshots

```bash
python3 ChemInsight3D.py
python3 ChemInsight3D.py first.cube second.cube
python3 ChemInsight3D.py --self-check
python3 ChemInsight3D.py --help
```

### Added in the current working tree

```bash
python3 ChemInsight3D.py molecule.fchk
python3 ChemInsight3D.py molecule.fck
python3 ChemInsight3D.py molecule.molden
python3 ChemInsight3D.py NBO.47 NBO.40
python3 ChemInsight3D.py NBO.47 NBO.keyfile
python3 ChemInsight3D.py NBO.47
python3 ChemInsight3D.py "folder with spaces/molecule.fchk"
```

Supply a real filename, not the literal word `fchk` or `molden`. Wavefunction startup opens the orbital picker after the window appears; it does not choose orbitals or begin a batch calculation. An explicit NBO key bypasses the key-selection dialog; a basis alone opens that dialog. The key must contain compatible NBO coefficient data.

Accepted forms are multiple cubes, one wavefunction source or one NBO basis/key pair. Missing files and unsupported combinations are rejected before creating the viewer. Arbitrary simultaneous wavefunction sources and mixed cube/wavefunction startup lists are not supported.

### Supporting tools

```bash
python3 localization_io.py molecule.fchk
python3 localization_io.py molecule.47 --key molecule.40 --space occupied_valence
python3 localization_io.py molecule.molden --space range --range 49-60 --use-native
python3 localization_io.py --help
python3 rebuild_file47.py input.47 output.47
python3 check_basis_ordering.py molecule.47
python3 build_native_extensions.py
```

Each tool defines its own options. Viewer startup arguments are not a general headless-analysis API. The current self-check additionally reports MP4/ffmpeg availability.

## 11. Runtime and distribution

- Source development targets Linux/WSL with Python 3.10; the repository also provides a Windows standalone-build workflow. The documented Windows build uses Python 3.12.
- The GUI/numerical stack uses NumPy, SciPy, pandas, PyQt5, PyVista, pyvistaqt, VTK, Matplotlib and Pillow. Exact package versions are pinned in `requirements.txt`.
- Optional native extensions accelerate overlap integrals, orbital-grid evaluation and localization; current native machinery also accelerates ESP integrals. Python fallback behavior is feature-dependent, and `--self-check` reports installed capabilities.
- Native builds require pybind11 and an appropriate C++ compiler; OpenMP is used where available. Build switches include `CXX`, `NO_OPENMP` and `NO_MARCH_NATIVE`.
- MP4 requires `imageio-ffmpeg`; GIF export does not. Bundles are intended to include the MP4 runtime dependency.
- `build_bundle.sh` and `build_bundle.ps1` package the application and dependencies. Users must keep the entire generated distribution, not copy just its executable.
- Linux bundles should be extracted using Linux tools onto the Linux filesystem, preserving links. Source changes require rebuilding a bundle before distribution.

See [README](README.md) for installation and build commands. Packaging support does not imply that every operating system, GPU or driver combination was tested.

## 12. Scientific interpretation and basis-order contract

1. **Preserve ordering:** source basis-function lists, AO coefficient rows and atom indices retain their reader-defined order. Temporary Lowdin/NAO transforms and orbital matching do not reorder input AOs.
2. **Require compatible data:** AO matching requires matching ordered bases/geometry; binary-grid calculations require matching physical points. Cubes alone lack full source matrices.
3. **Distinguish fields:** orbital phase, electron density, spin density, ESP and signed NCI density have different meanings/units. Imported cubes may need explicit interpretation.
4. **Assess finite-grid effects:** resolution, extent, interpolation and truncation affect normalization, profiles and real-space overlap.
5. **Interpret methods separately:** Mulliken, Lowdin, NAO, Mayer, Wiberg and NM partitions are not interchangeable observables.
6. **Inspect metadata:** correlated/natural-orbital energies, fractional occupations, effective-core charges and missing NBO companions require care.

This documentation task changes no application logic, numerical routines or basis ordering. Implementation-provenance statements for the six quantitative tools are in [ANALYSIS_METHODS.md](ANALYSIS_METHODS.md); they are not a legal certification of the full dependency tree.

## 13. Limits and verification status

- Release split-view routines are dormant: their toolbar entry is commented out. They are not a supported user workflow.
- Drag-and-drop import is not counted from old help text alone; no corresponding viewer drop-event workflow was found in the reviewed entry point.
- The reviewed tools do not establish full QTAIM topology/bond-critical-point searches, attachment/detachment analysis, charge fitting or interaction-energy calculations.
- Inputs remain constrained by RAM, cache disk space and graphics memory.
- GUI output requires working Qt/OpenGL. MP4 requires ffmpeg; optional extensions need compatible builds.
- Current-source availability is not release-binary availability; rebuild the bundle to distribute changes.

### Latest regression validation

The complete suite passed after the package reorganization and graphics-compatibility update: **449 tests and
162 subtests**, with **no exclusions**, using `python -m pytest -q`.

Additional checks passed:

- Live FCHK, Molden and NBO basis/key startup: each showed the main window and
  loaded its orbital picker (204 orbitals in each regression fixture).
- Fresh bundle-style source staging: all five packages import, CLI help runs,
  and the staged native-extension/ffmpeg self-check succeeds.
- All three native extensions and ffmpeg load in the development environment.
- Reader files, basis definitions and grid-evaluation routines remain unchanged.

The four historical render-reference failures were caused by fixtures inheriting
the viewer's white background while their reference images use black. The
fixture now explicitly chooses black, reproducing all four references exactly;
reference images and comparison tolerances were not changed. The previous Qt
theme crash did not recur in the complete verbose or quiet validation runs.
This does not certify every possible driver or GUI environment.

These are regression results for the current source tree. Full Windows/Linux
standalone binaries were not rebuilt in this validation; their source staging
was checked. Hidden tools remain hidden pending extensive scientific validation.

Existing tests cover startup dispatch, readers and Fe(CO)5 regressions, localization, populations/NAOs/bond indices, density/ESP/NCI, quantitative analysis, rendering/appearance/camera/lighting, mesh continuity, exports, sessions and cube storage.

### Graphics compatibility

Validated locally on 8 December 2026: 449 tests and 162 subtests passed,
including live Qt window checks in normal and compatibility modes.

Current code explicitly configures alpha planes and disables multisampling for
VTK depth peeling. `--safe-render` provides standard Cartesian line geometry
without the custom grid shader, FXAA, depth peeling or weighted OIT. Session
loads and figure exports retain the selected runtime mode. Safe-mode blending
is approximate; it does not modify scientific data or source basis ordering.
`--render-report PATH` writes JSON diagnostics from the actual Qt render window.
These changes require rebuilding older standalone bundles. Testing on the
reported affected hardware is still required to confirm its blank-viewport cause.

## 14. Implementation map

Application code is grouped into `viewer/`, `analysis/`, `dialogs/`,
`rendering/` and `exports/`. Readers, localization, storage and native-extension
wrappers retain their root locations in this step.

| Area | Main current sources |
|---|---|
| Viewer package | `viewer/` groups the twelve interface modules; the launch command and scientific source ordering are unchanged. |
| Startup/application | [ChemInsight3D.py](ChemInsight3D.py) |
| Import/save and orbital selection | [viewer/files.py](viewer/files.py), [dialogs/orbitals.py](dialogs/orbitals.py) |
| Readers | [fchk_read.py](fchk_read.py), [read_molden.py](read_molden.py), [nbo_read.py](nbo_read.py) |
| Geometry and surface grid | [viewer/scene.py](viewer/scene.py), [viewer/common.py](viewer/common.py), [rendering/mesh.py](rendering/mesh.py) |
| Appearance/lighting/camera | [viewer/appearance.py](viewer/appearance.py), [viewer/lighting.py](viewer/lighting.py), [rendering/style.py](rendering/style.py), [viewer/camera.py](viewer/camera.py) |
| Measurements | [viewer/measure.py](viewer/measure.py) |
| Metadata/source analysis | [source_details.py](source_details.py), [viewer/source_analysis.py](viewer/source_analysis.py) |
| Localization/density | [localization_io.py](localization_io.py), [localization_methods.py](localization_methods.py), [analysis/density.py](analysis/density.py) |
| Established analysis windows | [viewer/analysis.py](viewer/analysis.py), [dialogs/analysis.py](dialogs/analysis.py), [rendering/contour.py](rendering/contour.py) |
| Six quantitative tools | [analysis/quantitative.py](analysis/quantitative.py), [dialogs/scientific.py](dialogs/scientific.py) |
| Bond indices/NAOs | [analysis/bond_orders.py](analysis/bond_orders.py), [dialogs/bond_orders.py](dialogs/bond_orders.py), [analysis/nao.py](analysis/nao.py) |
| ESP/NCI/enclosure | [analysis/esp.py](analysis/esp.py), [analysis/nci.py](analysis/nci.py), [analysis/isosurface_fraction.py](analysis/isosurface_fraction.py) |
| Orbital energy diagrams | [analysis/energy_levels.py](analysis/energy_levels.py), [dialogs/energy_diagram.py](dialogs/energy_diagram.py) |
| Exports | [viewer/export.py](viewer/export.py), [exports/offscreen.py](exports/offscreen.py), [exports/animation.py](exports/animation.py), [exports/model.py](exports/model.py) |
| Persistence/cache | [viewer/sessions.py](viewer/sessions.py), [cube_store.py](cube_store.py), [source_cache.py](source_cache.py) |
| Build/distribution | [build_native_extensions.py](build_native_extensions.py), [build_bundle.sh](build_bundle.sh), [build_bundle.ps1](build_bundle.ps1) |

For each new release: update snapshot references; verify Added/Expanded rows against the new tag; check bundled dependencies and output formats; record fresh validation results. Keep proposed features separate from implemented functionality.
