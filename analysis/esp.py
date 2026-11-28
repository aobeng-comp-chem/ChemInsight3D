"""Molecular electrostatic potential (ESP) from a wavefunction's density matrix.

    V(C) = sum_A Z_A / |C - R_A|  -  sum_{mu nu} P_{mu nu} <mu| 1/|r - C| |nu>

in atomic units (hartree per elementary charge), with P the total (alpha +
beta) AO density matrix. The electronic integrals use McMurchie-Davidson: the
product of two primitive Gaussians is a sum of Hermite Gaussians about their
product centre P, and

    <a| 1/|r-C| |b> = (2 pi / p) sum_{tuv} E_tuv R_tuv(p, P - C).

The density matrix is folded in before any point is visited: functions of
one shell share their primitives, so every distinct pair of primitives (one
exponent and centre each) becomes one Hermite charge distribution H_tuv
(hermite_distributions). The potential at a point is then a sum over those
distributions, done in C++ (electron_density_opt_omp.hermite_potential, with
OpenMP) when the extension is built, else in NumPy.

Nuclear charges are the atomic numbers, so files using effective core
potentials are not handled.
"""
import math
import os

import numpy as np
from scipy.special import gamma as _gamma
from scipy.special import gammainc

PREFACTOR_SCREEN = 1.0e-14


# ── Boys function ────────────────────────────────────────────────────────────

def boys(n_max, t):
    """F_n(t) for n = 0..n_max, shape (n_max + 1, *t.shape)."""
    t = np.asarray(t, dtype=float)
    out = np.empty((n_max + 1,) + t.shape)
    small = t < 1e-10
    ts = np.where(small, 1.0, t)
    for n in range(n_max + 1):
        a = n + 0.5
        f = 0.5 * _gamma(a) * gammainc(a, ts) / ts ** a
        out[n] = np.where(small, 1.0 / (2 * n + 1) - t / (2 * n + 3), f)
    return out


# ── Basis bookkeeping ───────────────────────────────────────────────────────

def _shells(basis):
    """
    Functions grouped by (centre, exponents): [(centre_xyz, exps, C, monos, T, idx)]
    with C (nfunc, nprim) contraction coefficients, monos the shell's
    Cartesian monomials (l, m, n), T (nfunc, nmono) their coefficients and
    idx the functions' AO indices.
    """
    from bas_dict import dict_keys
    groups = {}
    for i, bf in enumerate(basis):
        centre = (float(bf["xcenter"]), float(bf["ycenter"]), float(bf["zcenter"]))
        key = (centre, tuple(float(e) for e in bf["exps"]))
        groups.setdefault(key, []).append(i)
    shells = []
    for (centre, exps), idx in groups.items():
        monos = []
        for i in idx:
            for powers in dict_keys[basis[i]["orb_val"]]["var_cnts"]:
                if tuple(powers) not in monos:
                    monos.append(tuple(powers))
        t = np.zeros((len(idx), len(monos)))
        c = np.array([np.asarray(basis[i]["coeffs"], dtype=float) for i in idx])
        for r, i in enumerate(idx):
            entry = dict_keys[basis[i]["orb_val"]]
            for coe, powers in zip(entry["coe"], entry["var_cnts"]):
                t[r, monos.index(tuple(powers))] += coe
        shells.append((np.array(centre), np.array(exps), c, monos, t, np.array(idx)))
    return shells


def _hermite_1d(lmax_a, lmax_b, a, b, xa, xb):
    """
    E[i, j, t] (shape (lmax_a+1, lmax_b+1, lmax_a+lmax_b+1, *a.shape)) for the
    product x_A^i x_B^j exp(-a x_A^2 - b x_B^2), vectorized over the primitive
    exponent arrays a and b (broadcast together).
    """
    p = a + b
    mu = a * b / p
    xp = (a * xa + b * xb) / p
    xpa, xpb = xp - xa, xp - xb
    shape = np.broadcast(a, b).shape
    tmax = lmax_a + lmax_b
    e = np.zeros((lmax_a + 1, lmax_b + 1, tmax + 2) + shape)
    e[0, 0, 0] = np.exp(-mu * (xa - xb) ** 2)
    inv2p = 0.5 / p
    for i in range(lmax_a + 1):
        for j in range(lmax_b + 1):
            if i == 0 and j == 0:
                continue
            if i > 0:
                prev, x = e[i - 1, j], xpa
            else:
                prev, x = e[i, j - 1], xpb
            for t in range(i + j + 1):
                val = x * prev[t]
                if t > 0:
                    val = val + inv2p * prev[t - 1]
                val = val + (t + 1) * prev[t + 1]
                e[i, j, t] = val
    return e[:, :, :tmax + 1]


def hermite_distributions(basis, density):
    """
    The electron density as Hermite charge distributions, grouped by order:
    {L: (p (M,), centre (M, 3), H (M, L+1, L+1, L+1))} with
    rho-potential(C) = sum (2 pi / p) sum_tuv H_tuv R_tuv(p, P - C).
    """
    shells = _shells(basis)
    out = {}
    for s1, (a_c, a_e, a_C, a_m, a_T, a_i) in enumerate(shells):
        for s2 in range(s1, len(shells)):
            b_c, b_e, b_C, b_m, b_T, b_i = shells[s2]
            d = density[np.ix_(a_i, b_i)]
            if s1 != s2:
                d = d + density[np.ix_(b_i, a_i)].T      # both orders, P symmetric
            # w[k, l, a, b]: weight of primitive pair (k, l), monomial pair (a, b)
            w = np.einsum("mn,mk,nl,ma,nb->klab", d, a_C, b_C, a_T, b_T, optimize=True)
            if not np.any(w):
                continue
            ea, eb = a_e[:, None], b_e[None, :]
            la = max(sum(m) for m in a_m)
            lb = max(sum(m) for m in b_m)
            ex = [_hermite_1d(la, lb, ea, eb, a_c[k], b_c[k]) for k in range(3)]
            L = la + lb
            h = np.zeros((len(a_e), len(b_e), L + 1, L + 1, L + 1))
            for ia, (ax, ay, az) in enumerate(a_m):
                for ib, (bx, by, bz) in enumerate(b_m):
                    wab = w[:, :, ia, ib]
                    if not np.any(wab):
                        continue
                    fx = np.moveaxis(ex[0][ax, bx], 0, -1)      # (K1, K2, L+1)
                    fy = np.moveaxis(ex[1][ay, by], 0, -1)
                    fz = np.moveaxis(ex[2][az, bz], 0, -1)
                    h += wab[:, :, None, None, None] * (
                        fx[:, :, :, None, None] * fy[:, :, None, :, None] * fz[:, :, None, None, :])
            p = ea + eb
            centre = (ea[..., None] * a_c + eb[..., None] * b_c) / p[..., None]
            keep = np.abs(h).reshape(h.shape[0], h.shape[1], -1).max(axis=-1) > PREFACTOR_SCREEN
            if not np.any(keep):
                continue
            bucket = out.setdefault(L, ([], [], []))
            bucket[0].append(p[keep])
            bucket[1].append(centre[keep])
            bucket[2].append(h[keep])
    return {L: (np.concatenate(ps), np.concatenate(cs), np.concatenate(hs))
            for L, (ps, cs, hs) in out.items()}


# ── Potential ─────────────────────────────────────────────────────────────────

def _hermite_r(L, p, x, y, z):
    """R_tuv for t+u+v <= L: array (L+1, L+1, L+1, *x.shape), vectorized."""
    t2 = p * (x * x + y * y + z * z)
    f = boys(L, t2)
    shape = x.shape
    r = {}
    for n in range(L + 1):
        r[(n, 0, 0, 0)] = (-2.0 * p) ** n * f[n]
    for s in range(1, L + 1):
        for t in range(s + 1):
            for u in range(s - t + 1):
                v = s - t - u
                for n in range(L - s + 1):
                    if t > 0:
                        val = x * r[(n + 1, t - 1, u, v)]
                        if t > 1:
                            val = val + (t - 1) * r[(n + 1, t - 2, u, v)]
                    elif u > 0:
                        val = y * r[(n + 1, t, u - 1, v)]
                        if u > 1:
                            val = val + (u - 1) * r[(n + 1, t, u - 2, v)]
                    else:
                        val = z * r[(n + 1, t, u, v - 1)]
                        if v > 1:
                            val = val + (v - 1) * r[(n + 1, t, u, v - 2)]
                    r[(n, t, u, v)] = val
    out = np.zeros((L + 1, L + 1, L + 1) + shape)
    for (n, t, u, v), val in r.items():
        if n == 0:
            out[t, u, v] = val
    return out


def electronic_potential_numpy(dists, points, chunk=256):
    """sum over distributions of (2 pi/p) sum H_tuv R_tuv(p, P - C), at each point (NumPy)."""
    points = np.asarray(points, dtype=float)
    out = np.zeros(len(points))
    for L, (p, centre, h) in dists.items():
        for start in range(0, len(p), chunk):
            pp = p[start:start + chunk, None]
            d = centre[start:start + chunk, None, :] - points[None, :, :]
            r = _hermite_r(L, pp, d[..., 0], d[..., 1], d[..., 2])     # (L+1,)*3 + (m, n)
            hh = h[start:start + chunk]
            out += np.einsum("mtuv,tuvmn->n", hh * (2 * np.pi / pp)[:, :, None, None], r,
                             optimize=True)
    return out


def _native():
    try:
        import electron_density_opt_omp as ext
    except ImportError:
        return None
    return ext if hasattr(ext, "hermite_potential") else None


def electronic_potential(dists, points, use_native=True):
    """Potential of the electron distributions (positive sign; electrons enter with minus in V)."""
    ext = _native() if use_native else None
    if ext is None:
        return electronic_potential_numpy(dists, points)
    points = np.ascontiguousarray(points, dtype=float)
    total = np.zeros(len(points))
    for L, (p, centre, h) in dists.items():
        total += np.asarray(ext.hermite_potential(
            int(L), np.ascontiguousarray(p, dtype=float), np.ascontiguousarray(centre, dtype=float),
            np.ascontiguousarray(h.reshape(len(p), -1), dtype=float), points))
    return total


def nuclear_potential(atom_info, points, bohr_const=0.529177249):
    """sum_A Z_A / |C - R_A| with atom_info (Z, x, y, z) in angstrom; points in bohr."""
    points = np.asarray(points, dtype=float)
    v = np.zeros(len(points))
    for z, *xyz in atom_info:
        r = np.linalg.norm(points - np.asarray(xyz, dtype=float) / bohr_const, axis=1)
        v += float(z) / np.maximum(r, 1e-12)
    return v


def esp_at_points(path, points, key_path=None, use_native=True, bohr_const=0.529177249):
    """Total ESP (hartree/e) of a source file at points (bohr)."""
    from analysis import bond_orders as bond_orders
    p_alpha, p_beta, _overlap, basis, atom_info = bond_orders.density_matrices(path, key_path)
    dists = hermite_distributions(basis, p_alpha + p_beta)
    return (nuclear_potential(atom_info, points, bohr_const)
            - electronic_potential(dists, points, use_native))


def esp_cube_data(path, grid_quality=75, ext_dist=4.0, bohr_const=0.529177249,
                  coarsen=2, key_path=None, use_native=True):
    """
    The ESP on a grid like the density cubes' (grid_utils.build_uniform_grid
    with the same quality and margin), every `coarsen`-th point along each
    axis: the ESP is smooth, and it is only used to colour a surface by
    interpolation. Returns a result dict in the viewer's cube format.
    """
    from analysis import bond_orders as bond_orders
    from grid_utils import build_uniform_grid
    p_alpha, p_beta, _overlap, basis, atom_info = bond_orders.density_matrices(path, key_path)
    coords_ang = np.array([a[1:] for a in atom_info], dtype=float)
    _pts, shape, spacing, origin, _cb = build_uniform_grid(
        coords_ang, grid_quality, ext_dist, bohr_const)
    axes = [np.arange(0, n, coarsen) * spacing[k] + origin[k] for k, n in enumerate(shape)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    points = np.stack((X, Y, Z), axis=-1).reshape(-1, 3)
    dists = hermite_distributions(basis, p_alpha + p_beta)
    v = nuclear_potential(atom_info, points, bohr_const) - electronic_potential(dists, points, use_native)
    dims = tuple(len(a) for a in axes)
    base = os.path.splitext(os.path.basename(path))[0]
    return {
        "index": 1, "label": f"{base}_ESP", "grid": v.reshape(dims),
        "nx": dims[0], "ny": dims[1], "nz": dims[2],
        "spacing": np.asarray(spacing) * coarsen, "origin": np.asarray(origin),
        "atom_info": atom_info, "bohr_const": bohr_const,
    }
