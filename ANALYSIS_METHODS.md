# Quantitative scientific analysis

The six tools remain implemented, but their entries in the viewer's **Analysis**
menu are intentionally hidden pending extensive testing. The descriptions below
record their methods; they are not currently exposed as normal menu workflows.
Every plot can be saved as PNG, PDF, or SVG, and tables can be exported as CSV. Heavy
calculations run in a background thread. Fragment definitions are saved with
viewer sessions. Analysis colours and selection highlights are temporary.

## Implementation provenance and basis ordering

`scientific_analysis.py` and `scientific_analysis_dialog.py` were independently
written for ChemInsight3D. No source code from another scientific program was
consulted, copied, translated, or ported to implement these additions. They use
this project's existing readers and numerical routines, plus the existing
NumPy, SciPy, Matplotlib, PyQt5, and PyVista dependencies. There are no new
third-party dependencies or vendored implementations.

The original ordered basis-function lists, contraction data, and AO coefficient
rows are inputs only. They are never sorted or permuted. Arrays loaded for the
new calculations are copied and marked read-only. An order-sensitive basis
fingerprint checks agreement between density and coefficient readers. Loaded
orbital-group metadata must match the source's ordered basis exactly.

Lowdin and NAO populations use temporary matrix transformations, not changes
to the source AO ordering. Orbital correspondence changes reported *orbital
column labels* only; phases are reported without changing coefficients. Rigid
alignment transforms sampling coordinates and preserves atom indices. Gaussian,
Molden, and NBO source tests verify that basis lists and coefficient rows remain
unchanged, including unrestricted alpha/beta input.

## Fragments and projected DOS

Enter disjoint groups as `Metal: 1` or `Ligand A: 2-5,8`. Atom numbers are
1-based in the existing source order. Unassigned atoms form an automatic group.

For AO coefficient column c and overlap S, the Mulliken AO contribution is
`c_mu * (S c)_mu`. Lowdin contributions are the squares of `S^(1/2) c`.
For computed NAO coefficients T, contributions are the squares of `T^T S c`.
AO/NAO contributions are summed by atom, then fragment, and divided by `c^T S c`.
Signed Mulliken contributions are preserved, so individual percentages can be
negative or exceed 100. Complete fragment contributions sum to 100 percent.

Use canonical source orbitals or a compatible loaded orbital group, including
localized orbitals. Tables can be filtered by fragment contribution; selecting
a table row updates its stacked contribution chart. Projected DOS is a sum of
unit-area Gaussian peaks weighted by fragment contribution. Choose the energy
window and FWHM in eV; the default window is -30 to +20 eV. Numerical sampling
resolves the peak width; spectra are evaluated in chunks to limit memory.
Peaks outside the selected window do not contribute their full area within it.
These weights describe orbital character, not electron counts.
Occupation-number fields in natural-orbital Molden files are not treated as
physical energies. PDOS is unavailable when valid energies are absent.

## Atomic charges and spin

These use complete alpha/beta AO density matrices, never selected-orbital
percentages. Mulliken populations are atomic sums of `diag(P_s S)`. Lowdin uses
`diag(S^(1/2) P_s S^(1/2))`; NAO uses `diag(T^T S P_s S T)`.

Electron population is alpha plus beta; spin population is alpha minus beta.
Atomic charge is effective nuclear charge minus electron population. Effective
nuclear charge is Z minus the core-electron count supplied by the existing
source/ECP handling. For Molden sources without explicit core information, that
handling may infer core counts; inspect the source when interpreting ECP results.
Fragment charges and spin populations are sums of their atomic values. No
negative-population clipping or charge renormalization is applied.

Atom colours require the shown geometry and atom order to agree with the source.
Colouring uses a symmetric blue-negative/red-positive scale and Ball and Stick
representation. The scale is reported in the analysis window.

## Density differences and grid diagnostics

A and B must cover the same points: dimensions, origins, spacing, and coordinate
units are checked. Cube scalar values are assumed to be atomic units. Coordinate
units are converted to bohr for quadrature, without rescaling field values.

Volume integrals use tensor-product trapezoidal weights. Positive and negative
parts of `rho_A - rho_B` give accumulation and depletion magnitudes and their
weighted spatial centres. A zero-weight centre is undefined. These signed
regions are not attachment/detachment density matrices and do not establish a
unique chemical charge-transfer decomposition.

Plane-integrated profiles project weighted grid samples onto x/y/z or an
atom-to-atom direction. Conservative bins preserve the net integral; cumulative
values include the complete current bin. Use finer grids/bins to check spatial
resolution. Measured difference cubes can be added to the viewer and saved.

Grid diagnostics integrate `psi^2` for orbitals and the raw field for densities
(including signed spin density). They report an optional expected integral,
absolute error, voxel spacing, and the share of absolute integrated weight in
the outermost voxel layer. Compare loaded grids of the *same state and field*
to inspect convergence. Neither boundary weight nor normalization alone is a
certified spatial error estimate. Imported positive orbitals may need an
explicit **Encloses as: Orbital** selection before analysis.

## Orbital correspondence

AO matching requires identical ordered basis identities and consistent overlap
matrices, including geometry. Normalized overlap is
`c_A^T S c_B / sqrt((c_A^T S c_A)(c_B^T S c_B))`.
A one-to-one assignment maximizes squared overlap; rectangular groups can leave
orbitals unmatched. Relative signs are reported. For near-degenerate A groups,
principal overlaps of the matched, orthonormalized subspaces help distinguish
internal rotations from a change in orbital space. They are not an automated
chemical identity classification.

Real-space comparison is available for two loaded orbital cubes, including
sources with different AO bases. It uses trilinear interpolation, trapezoidal
normalization, and optional proper rigid alignment with corresponding atom
indices (no reflections or atom permutations). The alignment RMSD and fraction
of A's probability inside B's grid are reported. Finite grids and interpolation
limit accuracy; compare finer and larger grids when overlaps are consequential.

## Interactive NCI scatter

The plot uses the existing reduced-density-gradient and density-Hessian
calculations. Only nonnegative total densities are accepted. Adjust the density
cutoff and maximum reduced gradient before computing. Values below 1e-30 are
zeroed in a temporary derivative input to avoid floating-point underflow.

The scatter display is deterministically sampled to at most 60000 points.
Rectangle selection evaluates every eligible grid point, highlighting up to
10000 of them in 3D. Complete or selected-region data can be exported as CSV.
NCI surfaces generated from this tab reuse the calculated fields and density
cutoff, with reduced-gradient isovalue 0.5. Signed-density colouring indicates
interaction character; it does not measure interaction energy.

## Bond and spherical profiles

The bond tool samples the actual straight line between two selected atom
positions, optionally extended beyond both ends. Values use trilinear
interpolation; outside-grid samples remain undefined. This line is not a QTAIM
bond path. Both distances and extension controls use angstrom in the UI.

Spherical profiles use a deterministic Fibonacci-sphere angular quadrature
about a selected atom. The angular average is of `psi^2` for orbitals or the raw
density field for densities. The radial shell function is `4 pi r^2 <f>`, and
radial trapezoidal integration gives the cumulative probability/electron/spin
integral. Angular coverage is reported at every radius. Outside-grid samples
contribute zero without renormalizing the remaining directions; truncated
spheres underestimate nonnegative integrals. Increase angular sampling and grid
resolution to assess convergence.
