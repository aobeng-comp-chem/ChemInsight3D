"""Natural atomic orbitals (NAOs) from an AO density and overlap matrix.

Written from the procedure published by Reed, Weinstock and Weinhold,
J. Chem. Phys. 83, 735 (1985), so that sources without NBO output (fchk,
Molden) get an NAO basis too:

1. Pre-NAOs. For each atom and angular momentum l, the density and overlap
   blocks of its AO functions are averaged over the 2l+1 components (which
   keeps the result spherically symmetric) and the generalized eigenproblem
   Gamma c = S c w is solved. Each eigenvector gives 2l+1 pre-NAOs with
   occupancy w.
2. The natural minimal basis (NMB): on each atom, the most occupied pre-NAOs
   of each l, as many as the free atom has occupied subshells of that l
   (fewer when an effective core potential replaces some). The NMB splits
   into core (the preceding noble gas's subshells, core_counts) and valence
   functions. The other pre-NAOs form the Rydberg set.
3. The core functions of all atoms are orthogonalized among themselves, which
   barely changes them. The valence NMB functions are Schmidt-orthogonalized
   to the core and then orthogonalized together, each weighted by its
   occupancy (occupancy-weighted symmetric orthogonalization, OWSO), so
   well-occupied functions change least.
4. The Rydberg functions are Schmidt-orthogonalized to the NMB, their
   atomic character is restored by repeating step 1 within each atom's
   Rydberg set, and they are orthogonalized among themselves (OWSO).
5. The density is diagonalized once more within each atom's
   component-averaged l blocks of the valence and Rydberg functions: the
   NAOs. The core functions are core NAOs as they are.

Gamma is the AO density in covariant form, S P S, with P the (alpha + beta)
bond-order density, so that each block's eigenvalues are occupancies.

Checked against NBO 7 for Fe(CO)5 (test_files/closed-shell/cfour): the
pre-NAOs equal NBO's .32 PNAOs and the NAOs NBO's .33 NAOs (tests/test_nao.py).
Keeping the core fixed (steps 3 and 5) is what makes the NAOs agree; with
the core in the OWSO and the final step they differ by up to 0.03 electrons
per atom.
"""
import numpy as np
from scipy.linalg import eigh

# Functions with less occupancy than this are weighted as if they had this much
# in their orthogonalization, so none has zero weight. Checked against NBO 6
# (Fe(CO)5 HF, NaCl HF and CCSD(T) natural orbitals): agreement stops improving
# below about 1e-7, while 1e-4 left differences of up to 5e-4 in Wiberg indices.
RYDBERG_WEIGHT_FLOOR = 1e-8


def _l_of(comp):
    from analysis.bond_orders import _L_OF
    return _L_OF[str(comp)[0].lower()]


def minimal_counts(z, core_electrons=0):
    """{l: number of NMB subshells} of an atom: its free-atom occupied subshells above the core."""
    from analysis.bond_orders import atom_configuration, core_subshells
    alpha, beta = atom_configuration(z)
    occupied = {shell for conf in (alpha, beta) for shell, occ in conf.items() if occ > 0}
    counts = {}
    for _n, l in occupied:
        counts[l] = counts.get(l, 0) + 1
    for l, k in core_subshells(core_electrons).items():
        counts[l] = counts.get(l, 0) - k
    return counts


_NOBLE_GASES = (2, 10, 18, 36, 54, 86)


def core_counts(z, core_electrons=0):
    """
    {l: number of core subshells} of an atom, above any effective core: the
    subshells of the preceding noble gas, plus the filled d (and 4f) shell
    that lies below the valence shell after a transition series (Ga-Kr:
    3d; In-Xe: 4d; Hf-Hg: 4f; Tl-Rn: 4f and 5d).
    """
    from analysis.bond_orders import atom_configuration, core_subshells
    z = int(z)
    gas = max((g for g in _NOBLE_GASES if g < z), default=0)
    shells = set()
    if gas:
        alpha, beta = atom_configuration(gas)
        shells = {shell for conf in (alpha, beta) for shell, occ in conf.items() if occ > 0}
    if 31 <= z <= 36:
        shells.add((3, 2))
    elif 49 <= z <= 54:
        shells.add((4, 2))
    elif 72 <= z <= 80:
        shells.add((4, 3))
    elif 81 <= z <= 86:
        shells |= {(4, 3), (5, 2)}
    counts = {}
    for _n, l in shells:
        counts[l] = counts.get(l, 0) + 1
    for l, k in core_subshells(core_electrons).items():
        counts[l] = max(0, counts.get(l, 0) - k)
    return counts


# Electrons an effective core potential can replace: whole subshells, shell by
# shell (see bond_orders.core_subshells).
ECP_SIZES = (0, 10, 28, 46, 60, 78)
# A core subshell holds about 2 electrons per function.
CORE_OCCUPANCY = 1.8


def detect_core_electrons(p, overlap, basis, atomic_numbers):
    """
    Electrons per atom an effective core potential replaces, for files that
    do not say (Molden files without [Pseudo]): the smallest ECP size whose
    remaining core subshells are all found, doubly occupied, among the
    atom's pre-NAOs. A basis without core functions (Ru def2-TZVP: tightest
    s exponent 16) cannot hold the 1s-3d shells, so ECP28 is the first size
    that fits.
    """
    overlap = np.asarray(overlap, dtype=float)
    gamma = overlap @ np.asarray(p, dtype=float) @ overlap
    nbas = overlap.shape[0]
    meta = [(int(bf["CENTER"]) - 1, _l_of(bf["orb_val"]), str(bf["orb_val"])) for bf in basis]
    _, pmeta, occ = _rotate(np.eye(nbas), meta, gamma, overlap, range(nbas))
    first_comp = {}
    by_shell = {}                     # (atom, l) -> occupancies, most occupied first
    for (atom, l, comp), o in zip(pmeta, occ):
        if first_comp.setdefault((atom, l), comp) == comp:
            by_shell.setdefault((atom, l), []).append(o)
    cores = []
    for atom, z in enumerate(atomic_numbers):
        found = 0
        for size in ECP_SIZES:
            if size >= int(z):
                break
            need = core_counts(int(z), size)
            if all(len(by_shell.get((atom, l), [])) >= k
                   and (k == 0 or by_shell[(atom, l)][k - 1] > CORE_OCCUPANCY)
                   for l, k in need.items()):
                found = size
                break
        cores.append(found)
    return cores


def _owso(t, overlap, weights):
    """
    Occupancy-weighted symmetric orthogonalization of the columns of t:
    T W (W S_T W)^-1/2. Evaluated as the polar factor of L^T T W (S = L L^T),
    which stays accurate when some weights are tiny.
    """
    x = t * np.asarray(weights, dtype=float)
    chol = np.linalg.cholesky(overlap)
    u, _, vt = np.linalg.svd(chol.T @ x, full_matrices=False)
    return np.linalg.solve(chol.T, u @ vt)


def _averaged_blocks(meta, members):
    """
    {(atom, l): (n_m, n_r) array of member indices}, one row per component,
    columns in the order the members are listed. meta[k] = (atom, l, comp).
    """
    groups = {}
    for k in members:
        atom, l, comp = meta[k]
        groups.setdefault((atom, l), {}).setdefault(comp, []).append(k)
    blocks = {}
    for key, by_comp in groups.items():
        rows = [by_comp[c] for c in sorted(by_comp)]
        if len({len(r) for r in rows}) != 1 or len(rows) != 2 * key[1] + 1:
            raise ValueError(f"Atom {key[0] + 1}: the l = {key[1]} functions do not form "
                             "complete sets of spherical components.")
        blocks[key] = np.array(rows, dtype=int)
    return blocks


def _natural_block(gamma, overlap, idx):
    """
    Component-averaged generalized eigenproblem of one (atom, l) block.
    idx: (n_m, n_r) indices into gamma/overlap. Returns (occupancies, vectors),
    most occupied first; vectors (n_r, n_r) are the radial coefficients.
    """
    g = np.mean([gamma[np.ix_(row, row)] for row in idx], axis=0)
    s = np.mean([overlap[np.ix_(row, row)] for row in idx], axis=0)
    g = 0.5 * (g + g.T)
    s = 0.5 * (s + s.T)
    w, c = eigh(g, s)
    order = np.argsort(-w, kind="stable")
    return w[order], c[:, order]


def _rotate(t, meta, gamma, overlap, members):
    """
    Replace the columns `members` of t by the natural functions of their
    (atom, l) blocks. Returns (new columns, their meta, their occupancies),
    ordered by atom, l, occupancy rank and component.
    """
    blocks = _averaged_blocks(meta, members)
    g = t.T @ gamma @ t
    s = t.T @ overlap @ t
    cols, new_meta, occ = [], [], []
    for (atom, l), idx in sorted(blocks.items()):
        w, c = _natural_block(g, s, idx)
        comps = [meta[row[0]][2] for row in idx]
        for k in range(c.shape[1]):
            for row, comp in zip(idx, comps):
                cols.append(t[:, row] @ c[:, k])
                new_meta.append((atom, l, comp))
                occ.append(w[k])
    return np.column_stack(cols), new_meta, np.array(occ)


def natural_atomic_orbitals(p, overlap, basis, atomic_numbers, core=None):
    """
    NAOs of the total bond-order density p (AO basis) with AO overlap.

    basis          : basis-function dicts (CENTER 1-based, orb_val spherical label)
    atomic_numbers : per atom
    core           : electrons per atom replaced by an effective core potential

    Returns (t, atoms_of, occupancies): t (nbas, nbas) holds one NAO per
    column (orthonormal: t^T S t = 1), atoms_of its 0-based atom.
    """
    overlap = np.asarray(overlap, dtype=float)
    p = np.asarray(p, dtype=float)
    nbas = overlap.shape[0]
    n_atoms = len(atomic_numbers)
    core = list(core) if core is not None else [0] * n_atoms
    gamma = overlap @ p @ overlap

    # 1-2: pre-NAOs, split into the natural minimal and Rydberg sets
    ao_meta = [(int(bf["CENTER"]) - 1, _l_of(bf["orb_val"]), str(bf["orb_val"])) for bf in basis]
    pnao, meta, occ = _rotate(np.eye(nbas), ao_meta, gamma, overlap, range(nbas))
    counts = [minimal_counts(int(z), c) for z, c in zip(atomic_numbers, core)]
    cores = [core_counts(int(z), c) for z, c in zip(atomic_numbers, core)]
    rank = {}
    kind = []
    for atom, l, comp in meta:                     # most occupied first within each component
        r = rank[(atom, l, comp)] = rank.get((atom, l, comp), -1) + 1
        kind.append("core" if r < cores[atom].get(l, 0)
                    else "valence" if r < counts[atom].get(l, 0) else "rydberg")
    kind = np.array(kind)
    cor, val, ryd = (np.flatnonzero(kind == k) for k in ("core", "valence", "rydberg"))

    def schmidt(x, against):
        return x - against @ (against.T @ overlap @ x)

    # 3: core functions orthogonalized among the atoms only; the valence
    #    minimal set Schmidt-orthogonalized to them, then OWSO
    c = _owso(pnao[:, cor], overlap, occ[cor]) if cor.size else np.zeros((nbas, 0))
    m = _owso(schmidt(pnao[:, val], c), overlap, np.maximum(occ[val], RYDBERG_WEIGHT_FLOOR))
    x_meta = [meta[k] for k in val]

    # 4: Rydbergs: Schmidt to the minimal set, natural again, then OWSO
    if ryd.size:
        r = schmidt(pnao[:, ryd], np.hstack([c, m]))
        r, ryd_meta, ryd_occ = _rotate(r, [meta[k] for k in ryd], gamma, overlap, range(ryd.size))
        r = _owso(r, overlap, np.maximum(ryd_occ, RYDBERG_WEIGHT_FLOOR))
        x = np.hstack([m, r])
        x_meta += ryd_meta
    else:
        x = m

    # 5: natural functions of each atom's valence + Rydberg l blocks; the
    #    core functions stay as they are
    t, final_meta, _ = _rotate(x, x_meta, gamma, overlap, range(len(x_meta)))
    t = np.hstack([c, t])
    atoms_of = np.array([meta[k][0] for k in cor] + [a for a, _l, _c in final_meta], dtype=int)
    return t, atoms_of, np.diag(t.T @ gamma @ t)
