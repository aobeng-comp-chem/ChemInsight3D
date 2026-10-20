"""Orbital energy levels: frontier orbitals, degenerate groups and density of states.

Energies are in Hartree and indices 0-based throughout; the dialog that draws
them converts units and numbers orbitals from 1.
"""
import numpy as np

HARTREE_TO = {"Ha": 1.0, "eV": 27.211386, "kcal/mol": 627.509474}

# Occupations above this count as occupied (closed-shell totals run 0-2,
# open-shell spin orbitals 0-1).
OCCUPIED_THRESHOLD = 0.3

# Levels closer than this (Hartree) are drawn as one degenerate group.
DEGENERACY_TOL = 1.0e-4


def frontier(energies, occupations, threshold=OCCUPIED_THRESHOLD):
    """
    (homo, lumo) indices: the highest-energy occupied and lowest-energy
    unoccupied orbital, each None when there is none. Uses energies, not
    positions, so an occupation pattern that is not aufbau still works.
    """
    e = np.asarray(energies, dtype=float)
    occ = np.asarray(occupations, dtype=float)[:e.size]
    occupied = np.flatnonzero(occ > threshold)
    empty = np.flatnonzero(occ <= threshold)
    homo = int(occupied[np.argmax(e[occupied])]) if occupied.size else None
    lumo = int(empty[np.argmin(e[empty])]) if empty.size else None
    return homo, lumo


def gap(energies, occupations, threshold=OCCUPIED_THRESHOLD):
    """LUMO - HOMO energy, or None without both."""
    homo, lumo = frontier(energies, occupations, threshold)
    if homo is None or lumo is None:
        return None
    return float(energies[lumo] - energies[homo])


def degenerate_groups(energies, tol=DEGENERACY_TOL):
    """
    Orbital indices grouped by energy, lowest first: each group holds levels
    within tol of the group's first (lowest) member.
    """
    e = np.asarray(energies, dtype=float)
    groups = []
    for i in np.argsort(e, kind="stable"):
        if groups and e[i] - e[groups[-1][0]] <= tol:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    return groups


def level_positions(energies, tol=DEGENERACY_TOL, width=1.0, spacing=0.15):
    """
    Horizontal (start, end) of each level's line in a column of the given
    width centred on 0: degenerate levels sit side by side, sharing the width.
    Returns an (n, 2) array indexed like energies.
    """
    pos = np.zeros((len(energies), 2))
    for group in degenerate_groups(energies, tol):
        k = len(group)
        seg = (width - spacing * (k - 1)) / k
        left = -width / 2
        for j, i in enumerate(group):
            start = left + j * (seg + spacing)
            pos[i] = (start, start + seg)
    return pos


def window(energies, occupations, below=10, above=10, threshold=OCCUPIED_THRESHOLD):
    """
    Energy range (Hartree) showing `below` levels under the HOMO and `above`
    over the LUMO, with a little margin; the whole spectrum when either
    frontier orbital is missing.
    """
    e = np.sort(np.asarray(energies, dtype=float))
    homo, lumo = frontier(energies, occupations, threshold)
    if homo is None or lumo is None:
        lo, hi = e[0], e[-1]
    else:
        h = int(np.searchsorted(e, energies[homo]))
        l = int(np.searchsorted(e, energies[lumo]))
        lo = e[max(0, h - below)]
        hi = e[min(e.size - 1, l + above)]
    margin = 0.05 * max(hi - lo, 1e-3)
    return float(lo - margin), float(hi + margin)


def density_of_states(energies, grid, fwhm, weights=None):
    """
    Gaussian-broadened density of states on grid (same unit as energies and
    fwhm): sum_i w_i g(E - e_i), each Gaussian of unit area, so the curve
    integrates to sum(w).
    """
    e = np.asarray(energies, dtype=float)
    w = np.ones_like(e) if weights is None else np.asarray(weights, dtype=float)
    grid = np.asarray(grid, dtype=float)
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    if sigma <= 0:
        raise ValueError("fwhm must be positive")
    z = (grid[:, None] - e[None, :]) / sigma
    return (np.exp(-0.5 * z * z) * w).sum(axis=1) / (sigma * np.sqrt(2.0 * np.pi))
