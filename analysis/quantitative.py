"""Independent numerical analyses for ChemInsight3D.

Original implementation using mathematical definitions and this project's
existing readers. AO rows are never sorted, permuted, normalized in place,
or written back. Population-basis transformations are temporary arrays.
Coordinates and integrals below use bohr; cube field values retain atomic
units even when their coordinate header uses angstrom.
"""
from dataclasses import dataclass
import hashlib
import json
import os

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import linear_sum_assignment
from scipy.integrate import cumulative_trapezoid

BOHR_TO_ANGSTROM = 0.529177
POPULATION_METHODS = ("Mulliken", "Lowdin", "NAO")


def basis_fingerprint(basis):
    """Order-sensitive AO identity, including contractions and centres."""
    rows = []
    for bf in basis:
        rows.append({k: np.asarray(v).tolist() if isinstance(v, (np.ndarray, list, tuple))
                     else v.item() if isinstance(v, np.generic) else v
                     for k, v in bf.items()})
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def _readonly(a):
    b = np.array(a, dtype=float, copy=True)
    b.setflags(write=False)
    return b


@dataclass(frozen=True)
class Wavefunction:
    path: str
    spin: str
    basis: list
    atom_info: list
    overlap: np.ndarray
    alpha_density: np.ndarray
    beta_density: np.ndarray
    core: tuple
    coefficients: object = None
    energies: object = None
    occupations: object = None
    basis_id: str = ""


def _orbital_metadata(path, key_path):
    from localization_io import _recognize_source_type, _get_occupation_arrays
    kind = _recognize_source_type(path)
    if kind == "fchk":
        from fchk_read import get_orbital_energies_and_occupations_fchk as read
        values = read(path)
    elif kind == "molden":
        from read_molden import get_orbital_energies_and_occupations_molden as read
        values = read(path)
    else:
        from nbo_read import get_orbital_energies_and_occupations as read
        values = read(key_path)
    _, oa, ob = _get_occupation_arrays(path, key_path=key_path)
    return values[0], values[2], oa, ob


def _load_orbitals(path, spin, identity):
    from analysis import bond_orders as bo
    from localization_io import get_localization_inputs, _recognize_source_type
    kind = _recognize_source_type(path)
    key = os.path.splitext(path)[0] + ".40" if kind == "nbo" else None
    ea, eb, oa, ob = _orbital_metadata(path, key)
    selected_spin = spin if ob is not None else "alpha"
    c, _, basis = get_localization_inputs(path, key_path=key, spin=selected_spin)
    if basis_fingerprint(basis) != identity:
        raise ValueError("Density and orbital readers returned different AO orders; analysis refused.")
    e, occ = (eb, ob) if selected_spin == "beta" else (ea, oa)
    if kind == "molden" and bo.is_natural_orbital_molden(ea, oa, eb, ob):
        e = None
    if occ is None or len(occ) != c.shape[1]:
        raise ValueError("Orbital occupations do not match the coefficient columns.")
    if e is not None and (len(e) != c.shape[1] or not np.all(np.isfinite(e))):
        e = None
    return _readonly(c), _readonly(e) if e is not None else None, _readonly(occ)


def load_wavefunction(path, spin="alpha", need_orbitals=True):
    """Read through existing APIs, verifying identical AO row identities."""
    from analysis import bond_orders as bo
    path = os.path.abspath(os.fspath(path))
    pa, pb, s, basis, atoms = bo.source_matrices(path)
    identity = basis_fingerprint(basis)
    core = bo.source_core_electrons(path, pa + pb, s, basis, atoms)
    c, e, occ = _load_orbitals(path, spin, identity) if need_orbitals else (None, None, None)
    if basis_fingerprint(basis) != identity:
        raise RuntimeError("The source AO basis changed during analysis.")
    return Wavefunction(path, spin, basis, atoms, _readonly(s), _readonly(pa), _readonly(pb),
                        tuple(core), c, e, occ, identity)


def orbitals_from_details(wave, details):
    """Use a loaded canonical/localized group without changing its AO rows."""
    from source_details import _serialise_basis_functions
    if details.get("basis_functions") != _serialise_basis_functions(wave.basis, wave.atom_info):
        raise ValueError("Loaded coefficients do not have the source's exact ordered AO basis.")
    rows = details.get("orbitals") or []
    c = np.array([o["coefficients"] for o in rows], dtype=float).T
    if c.ndim != 2 or c.shape[0] != len(wave.basis) or c.shape[1] == 0:
        raise ValueError("No compatible loaded orbital coefficients.")
    energies = np.array([o.get("energy") if o.get("energy") is not None else np.nan for o in rows])
    occ = np.array([o.get("occupation") if o.get("occupation") is not None else np.nan for o in rows])
    return _readonly(c), energies if np.all(np.isfinite(energies)) else None, occ, [o["index"] for o in rows]


def _atom_specification(specification):
    indices = set()
    for token in specification.replace(" ", "").split(","):
        if not token:
            raise ValueError("Each fragment needs atom numbers.")
        ends = token.split("-")
        if len(ends) == 1:
            values = [int(ends[0])]
        elif len(ends) == 2 and int(ends[0]) <= int(ends[1]):
            values = range(int(ends[0]), int(ends[1]) + 1)
        else:
            raise ValueError("Atom ranges must be ascending, for example 2-5.")
        indices.update(int(i) - 1 for i in values)
    return indices


def parse_fragments(text, n_atoms):
    """Name: 1,3-5; disjoint 1-based atoms, with an automatic remainder."""
    fragments, used = {}, set()
    for line in text.splitlines():
        if not line.strip():
            continue
        name, sep, specification = line.partition(":")
        name = name.strip()
        if not sep or not name or name in fragments:
            raise ValueError("Use unique fragment names followed by ': 1,3-5'.")
        indices = _atom_specification(specification)
        if not indices or min(indices) < 0 or max(indices) >= n_atoms or used & indices:
            raise ValueError("Fragments need valid, non-overlapping atom numbers.")
        fragments[name] = sorted(indices)
        used.update(indices)
    rest = [i for i in range(n_atoms) if i not in used]
    if rest:
        name = "Other atoms"
        while name in fragments:
            name += " (remaining)"
        fragments[name] = rest
    return fragments


def _overlap_root(s):
    w, v = np.linalg.eigh(s)
    if w.min() <= max(1e-12, w.max() * 1e-10):
        raise ValueError("Overlap is singular or poorly conditioned; population analysis refused.")
    return (v * np.sqrt(w)) @ v.T


def _population_basis(wave, method):
    from analysis import bond_orders as bo
    atoms = bo.ao_atoms(wave.basis, len(wave.atom_info))
    if method == "Mulliken":
        return None, atoms
    if method == "Lowdin":
        return _overlap_root(wave.overlap), atoms
    if method == "NAO":
        from analysis import nao as nao
        z = [int(a[0]) for a in wave.atom_info]
        t, atom_ids, _ = nao.natural_atomic_orbitals(
            wave.alpha_density + wave.beta_density, wave.overlap, wave.basis, z, list(wave.core))
        return t.T @ wave.overlap, atom_ids
    raise ValueError(f"Unknown population method {method}.")


def orbital_atom_weights(wave, method="Lowdin", coefficients=None):
    """Signed Mulliken or squared orthonormal populations, no clipping."""
    c = wave.coefficients if coefficients is None else np.asarray(coefficients, dtype=float)
    transform, atoms = _population_basis(wave, method)
    values = c * (wave.overlap @ c) if transform is None else (transform @ c) ** 2
    norm = np.einsum("ij,ij->j", c, wave.overlap @ c)
    if np.any(norm <= 1e-12):
        raise ValueError("An orbital has zero or negative overlap norm.")
    weights = np.zeros((len(wave.atom_info), c.shape[1]))
    np.add.at(weights, atoms, values / norm)
    return weights


def fragment_analysis(wave, fragments, method="Lowdin", coefficients=None,
                      energies=None, occupations=None, indices=None, fwhm_ev=0.4,
                      energy_window=None):
    from analysis.energy_levels import density_of_states, HARTREE_TO
    c = wave.coefficients if coefficients is None else coefficients
    atom_weights = orbital_atom_weights(wave, method, c)
    names = list(fragments)
    weights = np.array([atom_weights[fragments[name]].sum(axis=0) for name in names])
    e = wave.energies if coefficients is None else energies
    occ = wave.occupations if coefficients is None else occupations
    ids = list(range(1, c.shape[1] + 1)) if indices is None else indices
    result = dict(names=names, weights=weights, indices=ids, occupations=occ,
                  energies_ev=None, dos_energy=None, dos=None, method=method)
    if e is not None:
        ev = np.asarray(e) * HARTREE_TO["eV"]
        low, high = (ev.min() - 3 * fwhm_ev, ev.max() + 3 * fwhm_ev) if energy_window is None else energy_window
        if fwhm_ev <= 0 or high <= low:
            raise ValueError("DOS needs a positive FWHM and an ascending energy window.")
        n_grid = max(1200, int(np.ceil((high - low) * 8 / fwhm_ev)) + 1)
        if n_grid > 200000:
            raise ValueError("Narrow the DOS energy window or increase FWHM for a resolved spectrum.")
        grid = np.linspace(low, high, n_grid)
        dos = np.empty((len(weights), n_grid))
        for start in range(0, n_grid, 2000):
            for j, w in enumerate(weights):
                dos[j, start:start + 2000] = density_of_states(ev, grid[start:start + 2000], fwhm_ev, w)
        result.update(energies_ev=ev, dos_energy=grid, dos=dos)
    return result


def atomic_charge_spin(wave, method="Lowdin", fragments=None):
    """Full-density populations. Effective nuclear charges account for ECPs."""
    transform, atom_ids = _population_basis(wave, method)
    def populations(p):
        diagonal = np.diag(p @ wave.overlap) if transform is None else np.diag(transform @ p @ transform.T)
        return np.bincount(atom_ids, weights=diagonal, minlength=len(wave.atom_info))
    alpha, beta = populations(wave.alpha_density), populations(wave.beta_density)
    nuclear = np.array([a[0] for a in wave.atom_info], dtype=float) - np.array(wave.core)
    result = dict(alpha=alpha, beta=beta, electrons=alpha + beta, spin=alpha - beta,
                  charge=nuclear - alpha - beta, nuclear=nuclear, method=method,
                  total_electrons=float(np.trace((wave.alpha_density + wave.beta_density) @ wave.overlap)),
                  total_spin=float(np.trace((wave.alpha_density - wave.beta_density) @ wave.overlap)))
    result["fragments"] = {name: {key: float(result[key][ids].sum())
                                    for key in ("charge", "spin", "electrons")}
                           for name, ids in (fragments or {}).items()}
    return result


def grid_axes(cube):
    scale = 1.0 if cube["unit_bohr"] else 1.0 / BOHR_TO_ANGSTROM
    return [scale * (cube["origin"][k] + np.arange(cube["dimensions"][k]) * cube["spacing"][k])
            for k in range(3)]


def _quadrature(cube):
    axes = grid_axes(cube)
    if min(map(len, axes)) < 2:
        raise ValueError("Volume integration needs at least two points per axis.")
    weights = []
    for axis in axes:
        w = np.full(len(axis), abs(axis[1] - axis[0]))
        w[[0, -1]] *= 0.5
        weights.append(w)
    return axes, weights


def volume_integral(data, cube):
    _, (wx, wy, wz) = _quadrature(cube)
    return float(np.einsum("i,j,k,ijk->", wx, wy, wz, data, optimize=True))


def _centre(data, cube):
    axes, w = _quadrature(cube)
    total = volume_integral(data, cube)
    if total <= 1e-14:
        return None
    return np.array([np.einsum("i,j,k,ijk->", *(w[j] * axes[j] if j == k else w[j]
                                              for j in range(3)), data, optimize=True)
                     for k in range(3)]) / total


def density_difference(cube_a, cube_b, direction=(0, 0, 1), bins=120):
    from grid_utils import grid_mismatch
    mismatch = grid_mismatch(cube_a, cube_b)
    if mismatch:
        raise ValueError(mismatch)
    d = np.asarray(cube_a["data"], dtype=float) - np.asarray(cube_b["data"], dtype=float)
    if not np.all(np.isfinite(d)):
        raise ValueError("Density grids must contain finite values.")
    positive, negative = np.maximum(d, 0), np.maximum(-d, 0)
    gain, loss = volume_integral(positive, cube_a), volume_integral(negative, cube_a)
    cg, cl = _centre(positive, cube_a), _centre(negative, cube_a)
    projection, line = projected_density_profile(d, cube_a, direction, bins)
    return dict(data=d, gain=gain, loss=loss, net=gain - loss, gain_centre=cg, loss_centre=cl,
                centre_separation=None if cg is None or cl is None else float(np.linalg.norm(cg - cl)),
                position=projection, profile=line, cumulative=np.cumsum(line) * (projection[1] - projection[0]))


def projected_density_profile(data, cube, direction, bins=120):
    """Plane-integrated signed density via conservative projection bins."""
    axes, w = _quadrature(cube)
    u = np.array(direction, dtype=float)
    if not np.all(np.isfinite(u)) or np.linalg.norm(u) <= 1e-12:
        raise ValueError("The projection direction must be nonzero.")
    u /= np.linalg.norm(u)
    lo = sum(min(a[0] * d, a[-1] * d) for a, d in zip(axes, u))
    hi = sum(max(a[0] * d, a[-1] * d) for a, d in zip(axes, u))
    if int(bins) < 2:
        raise ValueError("Use at least two projection bins.")
    margin = max(1e-12, (hi - lo) * 1e-12)
    edges = np.linspace(lo - margin, hi + margin, int(bins) + 1)
    profile = np.zeros(int(bins))
    yz = axes[1][:, None] * u[1] + axes[2][None, :] * u[2]
    wyz = w[1][:, None] * w[2][None, :]
    for i, x in enumerate(axes[0]):
        hist, _ = np.histogram((x * u[0] + yz).ravel(), bins=edges,
                               weights=(np.asarray(data[i]) * w[0][i] * wyz).ravel())
        profile += hist
    return (edges[1:] + edges[:-1]) / 2, profile / np.diff(edges)


def grid_diagnostics(cube, kind="orbital", expected=None):
    data = np.asarray(cube["data"], dtype=float)
    if not np.all(np.isfinite(data)):
        raise ValueError("The grid contains non-finite values.")
    weight = data ** 2 if kind == "orbital" else data
    integral = volume_integral(weight, cube)
    magnitude = np.abs(weight)
    edge = magnitude.copy()
    edge[1:-1, 1:-1, 1:-1] = 0
    absolute_total = volume_integral(magnitude, cube)
    axes = grid_axes(cube)
    return dict(integral=integral, expected=expected,
                error=None if expected is None else integral - float(expected),
                boundary_fraction=volume_integral(edge, cube) / absolute_total if absolute_total > 0 else 0.0,
                spacing_bohr=[abs(a[1] - a[0]) for a in axes],
                bounds_bohr=[(float(a.min()), float(a.max())) for a in axes], kind=kind)


def orbital_matching(c_a, c_b, overlap, energies_a=None, degeneracy_tol=1e-4):
    """Normalized overlaps and one-to-one matching; no AO permutations."""
    a, b, s = np.asarray(c_a), np.asarray(c_b), np.asarray(overlap)
    if a.shape[0] != b.shape[0] or s.shape != (a.shape[0], a.shape[0]):
        raise ValueError("Orbital groups need the same ordered AO basis.")
    norm_a = np.einsum("ij,ij->j", a, s @ a)
    norm_b = np.einsum("ij,ij->j", b, s @ b)
    if np.any(norm_a <= 1e-12) or np.any(norm_b <= 1e-12):
        raise ValueError("Orbital norms must be positive.")
    amplitudes = (a.T @ s @ b) / np.sqrt(norm_a[:, None] * norm_b[None, :])
    if np.max(np.abs(amplitudes)) > 1 + 1e-5:
        raise ValueError("Overlap metric produced an unphysical normalized overlap.")
    scores = np.clip(amplitudes ** 2, 0, 1)
    ia, ib = linear_sum_assignment(-scores)
    matches = [(int(i), int(j), float(scores[i, j]), 1 if amplitudes[i, j] >= 0 else -1)
               for i, j in zip(ia, ib)]
    groups = []
    if energies_a is not None:
        from analysis.energy_levels import degenerate_groups
        paired = dict(zip(ia.tolist(), ib.tolist()))
        for group in degenerate_groups(energies_a, degeneracy_tol):
            target = [paired[i] for i in group if i in paired]
            if len(group) > 1 and len(target) == len(group):
                # Whiten each selected subspace, so nonorthogonal input groups
                # still give proper principal overlaps bounded by one.
                ga, gb = a[:, group], b[:, target]
                ua = ga @ np.linalg.inv(_overlap_root(ga.T @ s @ ga))
                ub = gb @ np.linalg.inv(_overlap_root(gb.T @ s @ gb))
                sv = np.linalg.svd(ua.T @ s @ ub, compute_uv=False)
                groups.append(dict(a=group, b=target, singular_values=sv))
    return dict(amplitudes=amplitudes, scores=scores, matches=matches, groups=groups)


def compare_wavefunctions(wave_a, wave_b, group_a=None, group_b=None):
    if wave_a.basis_id != wave_b.basis_id:
        raise ValueError("AO comparison requires identical ordered basis functions and geometry. Use grid comparison otherwise.")
    if not np.allclose(wave_a.overlap, wave_b.overlap, atol=1e-5, rtol=1e-5):
        raise ValueError("The two sources have inconsistent overlap metrics.")
    ca, ea, _, ids_a = group_a if group_a is not None else (
        wave_a.coefficients, wave_a.energies, wave_a.occupations, list(range(1, wave_a.coefficients.shape[1] + 1)))
    cb, _, _, ids_b = group_b if group_b is not None else (
        wave_b.coefficients, wave_b.energies, wave_b.occupations, list(range(1, wave_b.coefficients.shape[1] + 1)))
    result = orbital_matching(ca, cb, wave_a.overlap, ea)
    result.update(indices_a=ids_a, indices_b=ids_b)
    return result


def _atom_coordinates(cube):
    return np.asarray(cube["coordinates"], dtype=float) * (1 if cube["unit_bohr"] else 1 / BOHR_TO_ANGSTROM)


def rigid_alignment(moving, reference):
    """Row-vector rigid fit preserving atom indices, with no reflection."""
    moving, reference = np.asarray(moving), np.asarray(reference)
    if moving.shape != reference.shape or moving.ndim != 2 or moving.shape[1] != 3 or not len(moving):
        raise ValueError("Alignment requires matching ordered atom coordinates.")
    cm, cr = moving.mean(axis=0), reference.mean(axis=0)
    u, _, vt = np.linalg.svd((moving - cm).T @ (reference - cr))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    translation = cr - cm @ rotation
    rmsd = np.sqrt(np.mean(np.sum((moving @ rotation + translation - reference) ** 2, axis=1)))
    return rotation, translation, float(rmsd)


def sample_grid(cube, points, fill_value=np.nan):
    return RegularGridInterpolator(grid_axes(cube), np.asarray(cube["data"]),
                                   bounds_error=False, fill_value=fill_value)(np.asarray(points))


def compare_orbital_cubes(cube_a, cube_b, align=False):
    """Real-space normalized overlap; optional rigid fitting, no AO edits."""
    if not np.array_equal(cube_a["atoms"], cube_b["atoms"]):
        raise ValueError("Grid comparison requires the same atoms in the same atom order.")
    rotation, translation, rmsd = np.eye(3), np.zeros(3), None
    if align:
        rotation, translation, rmsd = rigid_alignment(_atom_coordinates(cube_b), _atom_coordinates(cube_a))
    axes, (wx, wy, wz) = _quadrature(cube_a)
    yy, zz = np.meshgrid(axes[1], axes[2], indexing="ij")
    yz_weight = wy[:, None] * wz[None, :]
    integral = included = total = 0.0
    for i, x in enumerate(axes[0]):
        points = np.column_stack((np.full(yy.size, x), yy.ravel(), zz.ravel()))
        sampled = sample_grid(cube_b, (points - translation) @ rotation.T)
        finite = np.isfinite(sampled)
        a = np.asarray(cube_a["data"][i]).ravel()
        weight = (wx[i] * yz_weight).ravel()
        integral += float(np.sum(a[finite] * sampled[finite] * weight[finite]))
        included += float(np.sum(a[finite] ** 2 * weight[finite]))
        total += float(np.sum(a ** 2 * weight))
    norm_b = volume_integral(np.asarray(cube_b["data"]) ** 2, cube_b)
    if total <= 0 or norm_b <= 0:
        raise ValueError("Orbital grids must have positive probability integrals.")
    amplitude = integral / np.sqrt(total * norm_b)
    return dict(amplitude=amplitude, score=amplitude ** 2, phase=1 if amplitude >= 0 else -1,
                a_coverage=included / total, rmsd_bohr=rmsd)


def nci_scatter(cube, rho_cutoff=0.05, s_max=2.0, max_points=60000):
    from analysis import nci as nci
    spacing = [a[1] - a[0] for a in grid_axes(cube)]
    rho = np.asarray(cube["data"], dtype=float)
    if np.any(rho < -1e-10) or not np.all(np.isfinite(rho)):
        raise ValueError("NCI needs a nonnegative total electron density, not an orbital or spin density.")
    # Values this small cannot contribute to the eligible scatter points;
    # removing them prevents floating-point underflow in rho**(4/3).
    safe_rho = np.where(rho > 1e-30, rho, 0.0)
    s, signed = nci.nci_grids(safe_rho, spacing, rho_cutoff=rho_cutoff, s_max=max(s_max, 2.0))
    idx = np.flatnonzero((rho > 1e-10) & (rho <= rho_cutoff) & (s < s_max))
    shown = idx[::max(1, int(np.ceil(len(idx) / max_points)))]
    return dict(s=s, signed=signed, indices=idx, displayed=shown,
                x=signed.ravel()[shown], y=s.ravel()[shown])


def nci_selection(result, rectangle):
    xmin, xmax, ymin, ymax = rectangle
    idx = result["indices"]
    x, y = result["signed"].ravel()[idx], result["s"].ravel()[idx]
    return idx[(x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)]


def grid_points(cube, flat_indices):
    ijk = np.array(np.unravel_index(flat_indices, cube["dimensions"])).T
    return np.asarray(cube["origin"]) + ijk * np.asarray(cube["spacing"])


def bond_profile(cube, atom_a, atom_b, samples=600, extension_angstrom=0.0):
    coords = _atom_coordinates(cube)
    start, end = coords[int(atom_a)], coords[int(atom_b)]
    vector = end - start
    length = np.linalg.norm(vector)
    if length <= 1e-12:
        raise ValueError("Choose two distinct atom positions.")
    extension = extension_angstrom / BOHR_TO_ANGSTROM
    distances = np.linspace(-extension, length + extension, int(samples))
    points = start + distances[:, None] * vector / length
    values = sample_grid(cube, points)
    return dict(distance=distances, values=values, length=length, coverage=float(np.isfinite(values).mean()))


def spherical_profile(cube, atom, radius_angstrom=2.0, radii=160, directions=512, kind="orbital"):
    """Fibonacci-sphere angular quadrature and radial trapezoidal integral.

    Outside-grid samples contribute zero and coverage is returned explicitly;
    no renormalization hides a truncated sphere.
    """
    n = int(directions)
    j = np.arange(n)
    z = 1 - 2 * (j + 0.5) / n
    angle = j * np.pi * (3 - np.sqrt(5))
    root = np.sqrt(1 - z * z)
    unit = np.column_stack((root * np.cos(angle), root * np.sin(angle), z))
    r = np.linspace(0, radius_angstrom / BOHR_TO_ANGSTROM, int(radii))
    if radius_angstrom <= 0:
        raise ValueError("Radius must be positive.")
    centre = _atom_coordinates(cube)[int(atom)]
    average, coverage = np.empty(len(r)), np.empty(len(r))
    for i, radius in enumerate(r):
        values = sample_grid(cube, centre + radius * unit)
        finite = np.isfinite(values)
        coverage[i] = finite.mean()
        field = values ** 2 if kind == "orbital" else values
        average[i] = np.where(finite, field, 0).sum() / n
    shell = 4 * np.pi * r ** 2 * average
    cumulative = cumulative_trapezoid(shell, r, initial=0)
    return dict(radius=r, average=average, shell=shell, cumulative=cumulative, coverage=coverage, kind=kind)
