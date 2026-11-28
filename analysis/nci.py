"""Non-covalent interaction (NCI) analysis from an electron-density grid.

Johnson et al., J. Am. Chem. Soc. 132, 6498 (2010). Two grids come out of
the density rho:

    s          the reduced density gradient |grad rho| / (2 (3 pi^2)^(1/3) rho^(4/3)).
               Its isosurface at small s (about 0.5) in low-density regions
               marks where molecules or fragments interact.
    sign(l2)rho  the density signed by the second eigenvalue of its Hessian:
               negative for attractive interactions (hydrogen bonds), near
               zero for van der Waals contact, positive for steric repulsion.
               It colours the s surface.

Derivatives are central finite differences on the grid (one-sided at the
edges), so a fine grid gives better surfaces; the regions NCI looks at have
low, smooth density, where finite differences do well. Points denser than
rho_cutoff (covalent bonds, cores) get s = S_BLANK so the s surface leaves
them out, as NCIPLOT does.
"""
import numpy as np

BOHR_PER_ANGSTROM = 1.0 / 0.529177

RHO_CUTOFF = 0.05          # e/bohr^3: denser points are not non-covalent
S_BLANK = 100.0            # s value given to points outside the analysis
DEFAULT_S_ISOVALUE = 0.5
DEFAULT_COLOR_RANGE = (-0.05, 0.05)
_CF = 2.0 * (3.0 * np.pi ** 2) ** (1.0 / 3.0)


def reduced_density_gradient(rho, spacing, rho_cutoff=RHO_CUTOFF):
    """
    (s, grad_rho) on the grid. spacing is (dx, dy, dz) in bohr. Points with
    rho > rho_cutoff or rho <= 0 get s = S_BLANK.
    """
    rho = np.asarray(rho, dtype=float)
    grad = np.gradient(rho, *spacing, edge_order=2)
    norm = np.sqrt(grad[0] ** 2 + grad[1] ** 2 + grad[2] ** 2)
    s = np.full(rho.shape, S_BLANK)
    ok = (rho > 0) & (rho <= rho_cutoff)
    s[ok] = norm[ok] / (_CF * rho[ok] ** (4.0 / 3.0))
    np.minimum(s, S_BLANK, out=s)
    return s, grad


def signed_density(rho, spacing, grad=None, mask=None, chunk=200_000):
    """
    sign(lambda_2) * rho, lambda_2 the middle eigenvalue of the density
    Hessian. Only points in mask (default: all) are evaluated; the rest get 0.
    """
    rho = np.asarray(rho, dtype=float)
    if grad is None:
        grad = np.gradient(rho, *spacing, edge_order=2)
    # Hessian components h[i][j] = d(grad_i)/d x_j, symmetrized.
    second = [np.gradient(g, *spacing, edge_order=2) for g in grad]
    idx = np.flatnonzero(mask) if mask is not None else np.arange(rho.size)
    out = np.zeros(rho.size)
    flat = [[second[i][j].ravel() for j in range(3)] for i in range(3)]
    rho_flat = rho.ravel()
    for start in range(0, idx.size, chunk):
        sel = idx[start:start + chunk]
        h = np.empty((sel.size, 3, 3))
        for i in range(3):
            for j in range(3):
                h[:, i, j] = 0.5 * (flat[i][j][sel] + flat[j][i][sel])
        lam2 = np.linalg.eigvalsh(h)[:, 1]
        out[sel] = np.sign(lam2) * rho_flat[sel]
    return out.reshape(rho.shape)


def nci_grids(rho, spacing, rho_cutoff=RHO_CUTOFF, s_max=2.0):
    """
    (s, sign(lambda_2) rho) for a density grid; the Hessian is only
    diagonalized where rho <= rho_cutoff and s < s_max, the only points an
    NCI surface or plot can show.
    """
    s, grad = reduced_density_gradient(rho, spacing, rho_cutoff)
    signed = signed_density(rho, spacing, grad, mask=s < s_max)
    return s, signed


def spacing_in_bohr(spacing, unit_bohr):
    """Grid spacing in bohr from a cube's spacing and units."""
    sp = np.asarray(spacing, dtype=float)
    return tuple(sp if unit_bohr else sp * BOHR_PER_ANGSTROM)
