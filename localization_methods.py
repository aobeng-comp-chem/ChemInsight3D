"""Boys localization and the dipole integrals it needs.

Boys localization (S. F. Boys, Rev. Mod. Phys. 32, 296 (1960)) maximizes

    L = sum_i sum_k (Q^k_ii)^2,   Q^k = C^T X_k C,

with X_x, X_y, X_z the AO dipole (position) matrices: sum_i |<i|r|i>|^2 is
largest when the orbital centroids are furthest apart, i.e. each orbital is
as compact as possible. The maximum is found by sequential 2x2 Jacobi
rotations (jacobi_localize), with the same pair rotation as Pipek-Mezey
localization in localization_io (J. Pipek, P. G. Mezey, J. Chem. Phys. 90,
4916 (1989)), applied to the dipole matrices instead of atomic charges.
"""
import time

import numpy as np

# Jacobi sweep controls. The relative objective tolerance is looser than
# Pipek-Mezey's 1e-10 in localization_io: Boys keeps finding tiny rotations
# among near-degenerate core orbitals (Fe 2p/3p in Fe(CO)5) that change the
# objective by ~1e-9 per sweep for hundreds of sweeps, while the orbitals
# themselves stopped changing after about 20.
_GAMMA_TOL = 1.0e-10
_COUPLING_TOL = 1.0e-14
_OBJECTIVE_ATOL = 1.0e-12
_OBJECTIVE_RTOL = 1.0e-8
MAX_SWEEPS = 2000


# ── Integrals ────────────────────────────────────────────────────────────────

def _overlap(basis, dict_keys):
    from overlap_matrix import get_overlap_matrix
    return np.asarray(get_overlap_matrix(basis, dict_keys, normalize_primitives=False,
                                         diagonal_only=False), dtype=float)


def dipole_matrices(basis):
    """
    (3, n, n) electronic position integrals <mu| x_k |nu> (bohr).

    x chi_nu = (x - X_nu) chi_nu + X_nu chi_nu, and (x - X_nu) chi_nu is
    chi_nu with every Cartesian term's x power raised by one, so each
    integral is an overlap: <mu|x|nu> = <mu|chi_nu^(x)> + X_nu <mu|nu>.
    The raised functions get their own keys in a copy of dict_keys.
    """
    from bas_dict import dict_keys
    keys = dict(dict_keys)
    raised = []
    for axis, centre in enumerate(("xcenter", "ycenter", "zcenter")):
        funcs = []
        for bf in basis:
            entry = dict_keys[str(bf["orb_val"])]
            key = f"{bf['orb_val']}*r{axis}"
            if key not in keys:
                powers = [list(p) for p in entry["var_cnts"]]
                for p in powers:
                    p[axis] += 1
                keys[key] = {"num_terms": entry["num_terms"], "coe": list(entry["coe"]),
                             "var_cnts": powers}
            funcs.append({**bf, "orb_val": key})
        raised.append(funcs)

    n = len(basis)
    s = _overlap(list(basis), dict_keys)
    out = np.empty((3, n, n))
    for axis, centre in enumerate(("xcenter", "ycenter", "zcenter")):
        shifted = _overlap(list(basis) + raised[axis], keys)[:n, n:]
        centres = np.array([float(bf[centre]) for bf in basis])
        x = shifted + s * centres[None, :]
        out[axis] = 0.5 * (x + x.T)
    return out


# ── Jacobi engine ─────────────────────────────────────────────────────────────

def _pair_angle(qss, qtt, qst):
    """
    Rotation angle maximizing sum_k (Q_ss^2 + Q_tt^2) for one pair (the
    Pipek-Mezey 2x2 rotation), or None when the pair is already stationary.
    """
    d = qss - qtt
    a = float(np.dot(qst, qst) - 0.25 * np.dot(d, d))
    b = float(np.dot(qst, d))
    if np.hypot(a, b) < _COUPLING_TOL:
        return None
    gamma = 0.25 * np.arctan2(b, -a)
    return None if abs(gamma) <= _GAMMA_TOL else gamma


def objective(q):
    """sum_k sum_i (Q^k_ii)^2."""
    diag = np.einsum("aii->ai", q)
    return float(np.sum(diag ** 2))


def jacobi_localize(q, seed=0, max_sweeps=MAX_SWEEPS):
    """
    Maximize sum_k sum_i (Q^k_ii)^2 over rotations U of the orbitals.

    q : (n_components, n, n) symmetric matrices in the orbital space; not changed.
    Returns (U, converged, sweeps): the localized orbitals are C @ U.
    """
    q = np.array(q, dtype=float)
    n = q.shape[1]
    u = np.eye(n)
    rng = np.random.default_rng(seed)
    prev = objective(q)
    for sweep in range(1, max_sweeps + 1):
        rotations = 0
        for s in rng.permutation(n):
            for t in range(n):
                if t == s:
                    continue
                gamma = _pair_angle(q[:, s, s], q[:, t, t], q[:, s, t])
                if gamma is None:
                    continue
                c, sn = np.cos(gamma), np.sin(gamma)
                rs, rt = q[:, s, :].copy(), q[:, t, :].copy()
                q[:, s, :], q[:, t, :] = c * rs + sn * rt, c * rt - sn * rs
                cs, ct = q[:, :, s].copy(), q[:, :, t].copy()
                q[:, :, s], q[:, :, t] = c * cs + sn * ct, c * ct - sn * cs
                us, ut = u[:, s].copy(), u[:, t].copy()
                u[:, s], u[:, t] = c * us + sn * ut, c * ut - sn * us
                rotations += 1
        current = objective(q)
        tol = _OBJECTIVE_ATOL + _OBJECTIVE_RTOL * max(abs(prev), abs(current))
        if rotations == 0 or abs(current - prev) <= tol:
            return u, True, sweep
        prev = current
    return u, False, max_sweeps


# ── Boys localization ────────────────────────────────────────────────────────

def boys_matrices(c, basis):
    """(3, n, n) Q^k = C^T X_k C for Boys localization."""
    x = dipole_matrices(basis)
    return np.einsum("mi,kmn,nj->kij", c, x, c, optimize=True)


def localize(c, method, basis, seed=0):
    """
    Localized orbitals C @ U for method 'boys'.

    Returns (c_localized, info) with info = {'converged', 'sweeps', 'objective', 'seconds'}.
    """
    if method != "boys":
        raise ValueError(f"Unknown localization method {method!r}; expected 'boys'.")
    start = time.perf_counter()
    q = boys_matrices(c, basis)
    u, converged, sweeps = jacobi_localize(q, seed=seed)
    q_final = np.einsum("ij,ajk,kl->ail", u.T, q, u, optimize=True)
    return c @ u, {"converged": converged, "sweeps": sweeps,
                   "objective": objective(q_final),
                   "seconds": time.perf_counter() - start}
