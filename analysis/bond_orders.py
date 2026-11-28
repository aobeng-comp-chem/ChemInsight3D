"""Bond indices from a wavefunction source (.fchk, .molden, NBO .47), in a chosen basis.

The definitions follow the author's nbotools package (bond_indices.py):

    Mayer               in any basis (the AO basis, or an NBO basis):
                        B_AB = 2 sum_{a in A, b in B} sum_s (P_s S)_ab (P_s S)_ba
    Wiberg              in an orthonormal basis (NBO's NAO basis gives NBO's
                        "Wiberg bond index matrix in the NAO basis"):
                        W_AB = 2 sum_{a in A, b in B} sum_s D_s,ab^2
    Nalewajski-Mrozek   in the NAO basis: the two-centre Wiberg part plus each
                        atom's one-centre (ionic + covalent) part, shared out
                        over its bonds in proportion to their Wiberg parts.

s runs over the alpha and beta spins, P_s is the AO density of spin s and
D_s = T^T S P_s S T its matrix in the basis T. For a closed shell (P_a = P_b =
P/2) these are nbotools' closed-shell formulas.

All three are given in every basis. Mayer indices use the basis as it is;
Wiberg and NM need orthonormal functions, so the AO, PNAO and PNHO bases are
Loewdin-orthogonalized first (S^-1/2 for the AO basis). In an orthonormal
basis (NAO, NHO) Mayer and Wiberg indices coincide.

P and S are the ones the source provides (source_matrices): the .47 file's
$OVERLAP and $DENSITY, an fchk's SCF densities (with the computed overlap, as
fchk files store none); for Molden both are computed from the orbitals.

An NBO basis is read from a key file (.32 PNAO, .33 NAO, .34 PNHO, .35 NHO).
Each of its functions is assigned to the atom holding most of it (Loewdin
shares), so only atom-centred bases can be used; NBO, NLMO and MO functions
span atoms.
Any source can also use NAOs built here from its density (nao.py), which is
how fchk and Molden files get an NAO basis.

The NM promolecule needs each NAO's shell (1s, 2s, 2p, ...). NBO numbers the
NAOs of one atom and angular component by orbital energy, so the shells are
rebuilt from the NAO energies (the Fock matrix of the .47 file) rather than
read from NBO's .46 label file; without a Fock matrix, occupancies are used.
Other bases of pure angular momentum (Loewdin AO, PNAO) are numbered the same
way, with the Fock matrix built from the orbital energies for fchk and Molden
files. Hybrids (NHO, PNHO) take the NAO promolecule, projected onto them.
The diagonal of every matrix holds the atom's total, the sum of its bond
indices to every other atom.
"""
import os

import numpy as np

METHOD_LABELS = {
    "mayer": "Mayer",
    "wiberg": "Wiberg",
    "nm": "Nalewajski–Mrozek",
}
METHODS = tuple(METHOD_LABELS)

# Key files whose functions sit on one atom each (see nbo_read._NBO_EXTENSION_TYPES).
ATOM_CENTRED_KEY_TYPES = ("PNAOs", "NAOs", "PNHOs", "NHOs")
# Of those, the ones whose functions mix angular momenta (hybrids).
HYBRID_KEY_TYPES = ("PNHOs", "NHOs")

# basis_path value for NAOs built from the density by nao.py (any source).
COMPUTED_NAO = "computed:NAO"
COMPUTED_NAO_LABEL = "NAOs (computed)"

# Bonds weaker than this are left out of bond_list() by default.
DEFAULT_THRESHOLD = 0.1

ORTHONORMAL_TOL = 1e-4          # max |T^T S T - 1| for an orthonormal basis


# ── densities and bases ───────────────────────────────────────────────────────

def density_matrices(path, key_path=None):
    """
    Alpha and beta AO density matrices of a source file.

    Returns (p_alpha, p_beta, overlap, basis, atom_info). Each P is
    C diag(n) C^T over that spin's orbitals, with n the occupations the
    reader reports, so fractional occupations (natural orbitals) count too.
    A closed-shell source reports total (0-2) occupations, which are split
    evenly between the two spins; p_beta is then the same object as p_alpha.

    NBO sources take the canonical MOs from the sibling .40 key file unless
    key_path names another one.
    """
    from localization_io import (_get_occupation_arrays, _recognize_source_type,
                                 get_localization_inputs)

    source_type = _recognize_source_type(path)
    if source_type == "nbo":
        import nbo_read as _nr
        key_path = key_path or os.path.splitext(path)[0] + ".40"
        if not os.path.exists(key_path):
            raise FileNotFoundError(
                f"Bond indices for NBO sources need the canonical MOs in a .40 "
                f"key file -- expected {key_path}.")
        _, _, atom_info = _nr.load_basis_headless(path)
    elif source_type == "fchk":
        import fchk_read as _fr
        _, _, atom_info = _fr.load_basis_from_fchk(path)
    elif source_type == "molden":
        import read_molden as _mr
        _, _, atom_info = _mr.load_basis_from_molden(path)
    else:
        raise ValueError(f"Unrecognized source file: {path}")

    _, occ_alpha, occ_beta = _get_occupation_arrays(path, key_path=key_path)
    c_alpha, overlap, basis = get_localization_inputs(path, key_path=key_path, spin="alpha")
    overlap = np.asarray(overlap, dtype=float)

    if occ_beta is None:
        p_alpha = _weighted_density(c_alpha, occ_alpha / 2.0)
        p_beta = p_alpha
    else:
        c_beta, _, _ = get_localization_inputs(path, key_path=key_path, spin="beta")
        p_alpha = _weighted_density(c_alpha, occ_alpha)
        p_beta = _weighted_density(c_beta, occ_beta)
    return p_alpha, p_beta, overlap, basis, atom_info


def source_matrices(path):
    """
    Alpha and beta AO density matrices and the AO overlap for bond indices,
    taken from the file where it stores them, so they are in the program's own
    basis-function convention (the one its key files and orbitals use):

        NBO (.47)  $OVERLAP and $DENSITY (or $DENSITY_ALPHA/_BETA); without
                   the BODM keyword $DENSITY holds S P S, converted to P
        .fchk      the Total and Spin SCF densities; fchk files store no
                   overlap, so it is fchk_read's computed AO overlap
        .molden    computed: density_matrices()

    Returns (p_alpha, p_beta, overlap, basis, atom_info); p_beta is p_alpha
    for a closed shell. Falls back to density_matrices() when a file lacks
    the matrices.
    """
    from localization_io import _recognize_source_type

    source_type = _recognize_source_type(path)
    if source_type == "nbo" and str(path).lower().endswith(".47"):
        import nbo_read as _nr
        basis, _, atom_info = _nr.load_basis_headless(path)
        is_open, mats = _nr.process_47_file(path, len(basis))
        overlap = mats.get("OVERLAP")
        keys = ("DENSITY_ALPHA", "DENSITY_BETA") if is_open else ("DENSITY",)
        # process_47_file fills a missing section with zeros
        if np.any(overlap) and all(np.any(mats.get(k)) for k in keys):
            overlap = np.asarray(overlap, dtype=float)
            with open(path, encoding="utf-8", errors="replace") as f:
                bodm = "BODM" in f.readline().upper()

            def as_p(d):
                d = np.asarray(d, dtype=float)
                if bodm:
                    return d
                return np.linalg.solve(overlap, np.linalg.solve(overlap, d).T).T  # S^-1 D S^-1

            if is_open:
                return (as_p(mats["DENSITY_ALPHA"]), as_p(mats["DENSITY_BETA"]),
                        overlap, basis, atom_info)
            p_half = 0.5 * as_p(mats["DENSITY"])
            return p_half, p_half, overlap, basis, atom_info

    elif source_type == "fchk":
        import fchk_read as _fr
        basis, _, atom_info = _fr.load_basis_from_fchk(path)
        p_alpha, p_beta = _fr._get_density_matrices(_fr._read_fchk_lines(path), len(basis))
        if p_alpha is not None:
            overlap = np.asarray(_fr.get_ao_overlap_matrix(path), dtype=float)
            if np.array_equal(p_alpha, p_beta):
                p_beta = p_alpha
            return p_alpha, p_beta, overlap, basis, atom_info

    return density_matrices(path)


def _weighted_density(cmo, occupations):
    """C diag(n) C^T for the columns of cmo that have an occupation."""
    occupations = np.asarray(occupations, dtype=float)
    n = min(cmo.shape[1], occupations.size)
    c = cmo[:, :n]
    return (c * occupations[:n]) @ c.T


def atom_projector(atoms_of, n_atoms):
    """(n_atoms, n) 0/1 matrix G with G[A, k] = 1 when function k sits on atom A (0-based)."""
    atoms_of = np.asarray(atoms_of, dtype=int)
    if atoms_of.size and (atoms_of.min() < 0 or atoms_of.max() >= n_atoms):
        raise ValueError(f"Atom indices run {atoms_of.min()}..{atoms_of.max()}, "
                         f"but there are {n_atoms} atoms.")
    g = np.zeros((n_atoms, atoms_of.size))
    g[atoms_of, np.arange(atoms_of.size)] = 1.0
    return g


def ao_atoms(basis, n_atoms):
    """0-based atom of each AO basis function (CENTER is 1-based)."""
    atoms = np.array([int(bf.get("CENTER", 0)) - 1 for bf in basis])
    if atoms.size and (atoms.min() < 0 or atoms.max() >= n_atoms):
        raise ValueError(f"Basis function centres run {atoms.min() + 1}..{atoms.max() + 1}, "
                         f"but there are {n_atoms} atoms.")
    return atoms


def key_basis(key_path, spin, nbas):
    """(nbas, nbas) AO coefficients of an NBO key file's functions, one per column."""
    import nbo_read as _nr
    t = np.asarray(_nr.load_transformation_matrix(key_path, spin), dtype=float).T
    if t.shape != (nbas, nbas):
        raise ValueError(f"{os.path.basename(key_path)} holds a {t.shape[0]} x {t.shape[1]} "
                         f"matrix; the AO basis has {nbas} functions.")
    return t


def atom_shares(t, overlap, ao_atom, n_atoms):
    """(n_atoms, n) Loewdin share of each basis function on each atom."""
    return atom_projector(ao_atom, n_atoms) @ lowdin_weights(t, overlap)


def lowdin_weights(t, overlap):
    """
    (nbas, n) weight of each AO in each column of t: (S^1/2 T)^2, which is
    never negative and sums to 1 for a normalized function. Mulliken weights
    T * (S T) can go negative with diffuse basis sets and then put a
    function on the wrong atom (RuCN6, def2-TZVP, correlated densities).
    """
    w, v = np.linalg.eigh(overlap)
    return ((v * np.sqrt(np.clip(w, 0.0, None))) @ v.T @ t) ** 2


def assign_atoms(t, overlap, ao_atom, n_atoms, name="basis"):
    """0-based atom of each column of t: the atom holding most of it (Loewdin shares)."""
    return atom_shares(t, overlap, ao_atom, n_atoms).argmax(axis=0)


def is_orthonormal(t, overlap, tol=ORTHONORMAL_TOL):
    m = t.T @ overlap @ t
    return bool(np.abs(m - np.eye(m.shape[0])).max() <= tol)


# ── indices ───────────────────────────────────────────────────────────────────

def _with_totals(blocks):
    """Zero the self terms, then put each atom's total on the diagonal."""
    b = np.array(blocks, dtype=float)
    np.fill_diagonal(b, 0.0)
    b = 0.5 * (b + b.T)
    np.fill_diagonal(b, b.sum(axis=1))
    return b


def mayer_indices(ps_alpha, ps_beta, atoms_of, n_atoms):
    """
    Mayer indices from (P S) of each spin expressed in the basis whose
    functions sit on atoms_of: 2 sum_s sum (PS)_ab (PS)_ba over atom blocks.
    """
    g = atom_projector(atoms_of, n_atoms)
    k = ps_alpha * ps_alpha.T + ps_beta * ps_beta.T
    return _with_totals(2.0 * g @ k @ g.T)


def wiberg_indices(d_alpha, d_beta, atoms_of, n_atoms):
    """Wiberg indices from the spin densities in an orthonormal basis: 2 sum_s sum D_ab^2."""
    g = atom_projector(atoms_of, n_atoms)
    k = d_alpha ** 2 + d_beta ** 2
    return _with_totals(2.0 * g @ k @ g.T)


def mayer_ao(p_alpha, p_beta, overlap, basis, n_atoms):
    """Mayer indices in the AO basis."""
    return mayer_indices(p_alpha @ overlap, p_beta @ overlap, ao_atoms(basis, n_atoms), n_atoms)


# ── Nalewajski-Mrozek ─────────────────────────────────────────────────────────

# Unpaired electrons of each free atom's ground state (nbotools' spin_diff).
# None: the element has no configuration here (handled in _SPECIAL or unsupported).
_SPIN_DIFF = {
    1: 1, 2: 0, 3: 1, 4: 0, 5: 1, 6: 2, 7: 3, 8: 2, 9: 1, 10: 0,
    11: 1, 12: 0, 13: 1, 14: 2, 15: 3, 16: 2, 17: 1, 18: 0, 19: 1, 20: 0,
    21: 1, 22: 2, 23: 3, 24: None, 25: 5, 26: 4, 27: 3, 28: 2, 29: None, 30: 0,
    31: 1, 32: 2, 33: 3, 34: 2, 35: 1, 36: 0, 37: 1, 38: 0, 39: 1, 40: 2,
    41: None, 42: None, 43: 5, 44: None, 45: None, 46: 0, 47: None, 48: 0, 49: 1, 50: 2,
    51: 3, 52: 2, 53: 1, 54: 0, 55: 1, 56: 0, 57: 1, 58: 2, 59: 3, 60: 4,
    61: 5, 62: 6, 63: 7, 64: 8, 65: 5, 66: 4, 67: 3, 68: 2, 69: 1, 70: 0,
    71: 1, 72: 2, 73: 3, 74: 4, 75: 5, 76: 4, 77: 3, 78: None, 79: None, 80: 0,
    81: 1, 82: 2, 83: 3, 84: 2, 85: 1, 86: 0, 87: 1, 88: 0, 89: None, 90: None,
    91: None, 92: 4, 93: 5, 94: 6, 95: 7, 96: 8, 97: 5, 98: 4, 99: 3, 100: 2,
    101: 1, 102: 0, 103: 1, 104: 2, 105: 3, 106: 4, 107: 5, 108: 4, 109: 3, 110: 2,
    111: 1, 112: 0, 113: 1, 114: 2, 115: 3, 116: 2, 117: 1, 118: 0,
}

# Aufbau order of subshells (n, l), as in nbotools' orbital list.
_AUFBAU = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (3, 2), (4, 1), (5, 0), (4, 2),
           (5, 1), (6, 0), (4, 3), (5, 2), (6, 1), (7, 0), (5, 3), (6, 2), (7, 1)]


def _fill(electrons):
    """
    {(n, l): occupation per component} for one spin with this many electrons,
    filled in Aufbau order; a partly filled last subshell is spread evenly
    over its components.
    """
    occ = {}
    for n, l in _AUFBAU:
        if electrons <= 0:
            break
        size = 2 * l + 1
        take = min(size, electrons)
        occ[(n, l)] = take / size
        electrons -= take
    return occ


def _config(core, extra):
    occ = _fill(core)
    occ.update(extra)
    return occ


def _special_configuration(z):
    """(alpha, beta) occupations for the elements nbotools configures by hand, or None."""
    full_d = {(3, 2): 1.0}
    if z == 24:                                           # Cr: [Ar] 3d5 4s1
        beta = _fill(9)
        return {**beta, (4, 0): 1.0, **full_d}, beta
    if z == 29:                                           # Cu: [Ar] 3d10 4s1
        alpha = {**_fill(9), **full_d, (4, 0): 1.0}
        return alpha, {**alpha, (4, 0): 0.0}
    if z == 41:                                           # Nb
        beta = _fill(18)
        return {**beta, (4, 2): 1.0, (5, 0): 0.0}, beta
    if z == 42:                                           # Mo
        beta = _fill(18)
        return {**beta, (4, 2): 1.0, (5, 0): 1.0}, beta
    if z == 44:                                           # Ru
        return (_config(18, {(4, 2): 1.0, (5, 0): 1.0}),
                _config(18, {(4, 2): 0.4, (5, 0): 0.0}))
    if z == 45:                                           # Rh
        return (_config(18, {(4, 2): 1.0, (5, 0): 1.0}),
                _config(18, {(4, 2): 0.8, (5, 0): 0.0}))
    if z == 47:                                           # Ag
        alpha = _config(18, {(4, 2): 1.0, (5, 0): 1.0})
        return alpha, {**alpha, (5, 0): 0.0}
    if z == 78:                                           # Pt
        return (_config(27, {(6, 0): 1.0, (4, 3): 1.0, (5, 2): 1.0}),
                _config(27, {(6, 0): 0.0, (4, 3): 1.0, (5, 2): 0.8}))
    if z == 79:                                           # Au
        alpha = _config(27, {(6, 0): 1.0, (4, 3): 1.0, (5, 2): 1.0})
        return alpha, {**alpha, (6, 0): 0.0}
    return None


def atom_configuration(z):
    """
    (alpha, beta) subshell occupations of the free atom with atomic number z,
    each {(n, l): occupation per component}, as nbotools builds its promolecule.
    """
    special = _special_configuration(z)
    if special is not None:
        return special
    diff = _SPIN_DIFF.get(z)
    if diff is None:
        raise ValueError(f"No free-atom configuration for atomic number {z}.")
    alpha = (z + diff) // 2
    return _fill(alpha), _fill(z - alpha)


_L_OF = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5, "i": 6}


def core_subshells(core_electrons):
    """
    {l: number of subshells} an effective core potential of this many
    electrons replaces. ECP cores are whole subshells taken shell by shell
    (ECP10: 1s 2s 2p; ECP28: ... 3s 3p 3d; ECP46: ... 4s 4p 4d; ECP60: ... 4f).
    """
    removed, left = {}, int(core_electrons)
    for n in range(1, 8):
        for l in range(n):
            if left <= 0:
                return removed
            capacity = 2 * (2 * l + 1)
            if left < capacity:
                raise ValueError(f"An effective core of {core_electrons} electrons is not "
                                 "made of whole subshells.")
            removed[l] = removed.get(l, 0) + 1
            left -= capacity
    return removed


def core_electrons(path, n_atoms):
    """
    Electrons each atom's effective core potential replaces: atomic number -
    nuclear charge, from the .47 $COORD block, the fchk "Nuclear charges" or
    a Molden [Pseudo] section. 0 for every atom when the file does not say.
    """
    lower = str(path).lower()
    try:
        if lower.endswith(".47"):
            import nbo_read as _nr
            with open(path, encoding="utf-8", errors="replace") as f:
                rows, _, _ = _nr._atom_data_from_content(f.read())
            if len(rows) == n_atoms:
                return [int(z) - int(charge) for z, charge, *_ in rows]
        elif lower.endswith((".fchk", ".fck")):
            import fchk_read as _fr
            lines = _fr._read_fchk_lines(path)
            z = _fr._parse_array(lines, "Atomic numbers", int)
            charge = _fr._parse_array(lines, "Nuclear charges", float)
            if z is not None and charge is not None and len(z) == len(charge) == n_atoms:
                return [int(a) - int(round(float(c))) for a, c in zip(z, charge)]
        elif lower.endswith(".molden"):
            return _molden_core_electrons(path, n_atoms) or [0] * n_atoms
    except Exception:
        pass
    return [0] * n_atoms


def source_core_electrons(path, p, overlap, basis, atom_info):
    """
    Core electrons per atom for the NAOs and the NM promolecule: what the file
    says (core_electrons), and for a Molden file without a [Pseudo] section,
    what its density shows (nao.detect_core_electrons).
    """
    n_atoms = len(atom_info)
    if str(path).lower().endswith(".molden"):
        core = None
        try:
            core = _molden_core_electrons(path, n_atoms)
        except Exception:
            pass
        if core is None:
            from analysis import nao as _nao
            z = [int(round(float(a[0]))) for a in atom_info]
            core = _nao.detect_core_electrons(p, overlap, basis, z)
        return core
    return core_electrons(path, n_atoms)


def _molden_core_electrons(path, n_atoms):
    """
    Core electrons from a Molden [Pseudo] section (rows: symbol, atom number,
    charge), or None when the file has no such section.
    """
    from elements import ELEMENT_DATA
    z_of = {data[0].lower(): z for z, data in ELEMENT_DATA.items()}
    core = None
    section = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("["):
                section = s.split("]")[0][1:].strip().lower()
                continue
            parts = s.split()
            if section == "pseudo" and core is None:
                core = [0] * n_atoms
            if section == "pseudo" and len(parts) >= 3:
                z = z_of.get(parts[0].lower())
                atom = int(parts[1]) - 1
                if z is not None and 0 <= atom < n_atoms:
                    core[atom] = int(z) - int(round(float(parts[2])))
    return core


def nao_shells(t, overlap, basis, atoms_of, energies, core=None):
    """
    (n, l) of each NAO (column of t).

    l and the angular component come from the AO functions that make up the
    NAO. Within one atom and component, NAOs are numbered in order of energy,
    as NBO numbers the core and valence NAOs: Fe's "4s" is the NAO of lower
    energy even when a Rydberg NAO holds more electrons. NBO's numbering of
    the Rydberg NAOs among themselves follows no rule found here and can
    differ, which does not matter for the promolecule: it puts no electrons
    in Rydberg shells. Numbering starts above any subshells an effective core
    potential replaces (core: electrons per atom), so Ru with ECP28 starts at
    4s, 4p and 4d.
    """
    n_atoms = int(np.max(atoms_of)) + 1
    skip = [core_subshells(c) for c in (core or [0] * n_atoms)]
    comps = [str(bf["orb_val"]) for bf in basis]
    contrib = lowdin_weights(t, overlap)
    ao_atom = np.array([int(bf["CENTER"]) - 1 for bf in basis])
    groups = {}
    shells = [None] * t.shape[1]
    for k in range(t.shape[1]):
        on_atom = np.flatnonzero(ao_atom == atoms_of[k])
        weight = {}
        for mu in on_atom:
            weight[comps[mu]] = weight.get(comps[mu], 0.0) + contrib[mu, k]
        comp = max(weight, key=weight.get)
        groups.setdefault((int(atoms_of[k]), comp), []).append(k)
    for (atom, comp), ks in groups.items():
        l = _L_OF[comp[0].lower()]
        first = l + 1 + skip[atom].get(l, 0)
        for rank, k in enumerate(sorted(ks, key=lambda k: energies[k])):
            shells[k] = (first + rank, l)
    return shells


def promolecule_diagonals(shells, atoms_of, atomic_numbers):
    """Alpha and beta promolecule NAO occupations (diagonals) for each NAO."""
    configs = {z: atom_configuration(z) for z in set(atomic_numbers)}
    alpha = np.zeros(len(shells))
    beta = np.zeros(len(shells))
    for k, shell in enumerate(shells):
        conf_a, conf_b = configs[atomic_numbers[atoms_of[k]]]
        alpha[k] = conf_a.get(shell, 0.0)
        beta[k] = conf_b.get(shell, 0.0)
    return alpha, beta


def nm_indices(d_alpha, d_beta, prom_alpha, prom_beta, atoms_of, n_atoms):
    """
    Nalewajski-Mrozek indices in the NAO basis (nbotools' "set 3"):

        V_AB   = 2 sum_s sum_{a in A, b in B} D_s,ab^2           (two-centre)
        ion_A  = sum_s sum_{a in A} D_s,aa (D_s,aa - Prom_s,aa)   (one-centre ionic)
        cov_A  = 2 sum_s sum_{a < a' in A} D_s,aa'^2              (one-centre covalent)
        NM_AB  = V_AB + w_A,AB (ion_A + cov_A) + w_B,AB (ion_B + cov_B),
                 w_A,AB = V_AB / sum_C V_AC
    """
    g = atom_projector(atoms_of, n_atoms)
    sq = d_alpha ** 2 + d_beta ** 2
    v = 2.0 * g @ sq @ g.T
    v_diag = np.diag(v).copy()
    np.fill_diagonal(v, 0.0)
    da, db = np.diag(d_alpha), np.diag(d_beta)
    ion = g @ (da * (da - prom_alpha) + db * (db - prom_beta))
    # sum over a < a' within an atom = (sum over all pairs - diagonal) / 2, times 2
    cov = v_diag / 2.0 - g @ (da ** 2 + db ** 2)
    one_centre = ion + cov
    totals = v.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(totals[:, None] > 0, v / totals[:, None], 0.0)    # w[A, B] = w_A,AB
    nm = v + w * one_centre[:, None] + (w * one_centre[:, None]).T
    return _with_totals(nm)


# ── driver ────────────────────────────────────────────────────────────────────

def lowdin_basis(t, overlap):
    """
    Symmetrically (Loewdin) orthonormalized functions T (T^T S T)^-1/2, one
    per column; t None is the AO basis (giving S^-1/2). Of all orthonormal
    sets, these stay closest to the original functions, so each keeps its
    atom and angular character.
    """
    m = overlap if t is None else t.T @ overlap @ t
    w, v = np.linalg.eigh(m)
    inv_sqrt = (v / np.sqrt(w)) @ v.T
    return inv_sqrt if t is None else t @ inv_sqrt


def is_natural_orbital_molden(e_alpha, o_alpha, e_beta=None, o_beta=None):
    """
    True when a Molden file holds natural orbitals of a correlated method:
    their "Ene=" fields carry the occupation numbers.
    """
    pairs = [(e, o) for e, o in ((e_alpha, o_alpha), (e_beta, o_beta))
             if e is not None and o is not None and len(e)]
    return bool(pairs) and all(
        len(e) == len(o) and np.allclose(np.asarray(e, dtype=float), np.asarray(o, dtype=float),
                                         rtol=0.0, atol=1e-8)
        for e, o in pairs)


def ao_fock(path, overlap):
    """
    Spin-averaged AO Fock matrix (covariant), or None: the .47 $FOCK, else
    S C diag(e) C^T S from the orbitals and their energies.

    None for a correlated wavefunction (natural orbitals), which has no
    orbital energies: a .47 file without $FOCK, or a Molden file whose
    "energies" are the occupation numbers.
    """
    from localization_io import _recognize_source_type, get_localization_inputs

    nbas = overlap.shape[0]
    source_type = _recognize_source_type(path)
    if source_type == "nbo" and str(path).lower().endswith(".47"):
        import nbo_read as _nr
        is_open, mats = _nr.process_47_file(path, nbas)
        focks = [mats.get(k) for k in (("FOCK_ALPHA", "FOCK_BETA") if is_open else ("FOCK",))]
        if all(np.any(f) for f in focks):                 # missing sections come back as zeros
            return np.mean([np.asarray(f, dtype=float) for f in focks], axis=0)
        return None
    try:
        key_path = None
        if source_type == "nbo":
            import nbo_read as _nr
            key_path = os.path.splitext(path)[0] + ".40"
            e_alpha, _, e_beta, _ = _nr.get_orbital_energies_and_occupations(key_path)
        elif source_type == "fchk":
            import fchk_read as _fr
            e_alpha, _, e_beta, _ = _fr.get_orbital_energies_and_occupations_fchk(path)
        elif source_type == "molden":
            import read_molden as _mr
            e_alpha, o_alpha, e_beta, o_beta = _mr.get_orbital_energies_and_occupations_molden(path)
            if is_natural_orbital_molden(e_alpha, o_alpha, e_beta, o_beta):
                return None
        else:
            return None
        focks = []
        for spin, e in (("alpha", e_alpha), ("beta", e_beta)):
            if e is None or len(e) == 0:
                continue
            c, _, _ = get_localization_inputs(path, key_path=key_path, spin=spin)
            e = np.asarray(e, dtype=float)
            if c.shape[1] != e.size or not np.all(np.isfinite(e)):
                return None
            sc = overlap @ c
            focks.append((sc * e) @ sc.T)
        return np.mean(focks, axis=0) if focks else None
    except Exception:
        return None


def _promolecule(path, kind, basis_path, u_alpha, u_beta, d_alpha, d_beta,
                 overlap, basis, atoms_of, atom_info, core):
    """
    Alpha and beta promolecule occupations (diagonals) in the orthonormal
    basis u, and notes.

    The free-atom configurations are put on reference functions of pure
    angular momentum whose shells (1s, 2s, 2p, ...) are numbered by energy
    (nao_shells). For AO, NAO and PNAO bases these are the basis functions
    themselves; hybrids (NHO, PNHO) mix s, p and d, so the reference is the
    NAO basis beside them (else the Loewdin AO basis) and each hybrid gets
    the reference occupations weighted by its overlap with them.
    """
    n_atoms = len(atom_info)
    nbas = overlap.shape[0]
    z = [int(round(float(a[0]))) for a in atom_info]
    notes = []
    ref_alpha, ref_beta, ref_atoms = u_alpha, u_beta, atoms_of
    ref_d = (d_alpha, d_beta)
    if kind in HYBRID_KEY_TYPES:
        nao_path = os.path.splitext(basis_path)[0] + ".33"
        ao_atom = ao_atoms(basis, n_atoms)
        if os.path.exists(nao_path):
            ref_alpha = key_basis(nao_path, "alpha", nbas)
            ref_beta = key_basis(nao_path, "beta", nbas) if u_beta is not u_alpha else ref_alpha
            ref_atoms = assign_atoms(ref_alpha, overlap, ao_atom, n_atoms, name="NAOs")
            reference = "NAO"
        else:
            ref_alpha = ref_beta = lowdin_basis(None, overlap)
            ref_atoms = ao_atom
            reference = "Löwdin-orthogonalized AO"
        notes.append(f"{kind} mix angular momenta, so the Nalewajski–Mrozek promolecule "
                     f"is set up in the {reference} basis and projected onto them.")
        ref_d = None

    fock = ao_fock(path, overlap)
    if fock is not None:
        energies = np.diag(ref_alpha.T @ fock @ ref_alpha)
    else:
        if ref_d is None:
            # P = U D U^T for orthonormal U; then into the reference functions
            ref_d = [r.T @ overlap @ (u @ d @ u.T) @ overlap @ r
                     for r, u, d in ((ref_alpha, u_alpha, d_alpha), (ref_beta, u_beta, d_beta))]
        energies = -(np.diag(ref_d[0]) + np.diag(ref_d[1]))
        notes.append("No Fock matrix or orbital energies (a correlated wavefunction: natural "
                     "orbitals, or a .47 file without $FOCK): the promolecule's shells were "
                     "numbered by occupancy, which can differ from NBO's energy-based labels.")
    shells = nao_shells(ref_alpha, overlap, basis, ref_atoms, energies, core=core)
    occ_alpha, occ_beta = promolecule_diagonals(shells, ref_atoms, z)
    if ref_alpha is u_alpha:
        return occ_alpha, occ_beta, notes
    prom_alpha = ((u_alpha.T @ overlap @ ref_alpha) ** 2) @ occ_alpha
    prom_beta = ((u_beta.T @ overlap @ ref_beta) ** 2) @ occ_beta
    return prom_alpha, prom_beta, notes


def compute_bond_orders(path, key_path=None, basis_path=None):
    """
    Mayer, Wiberg and Nalewajski-Mrozek bond-index matrices of a source file.

    basis_path None is the AO basis; COMPUTED_NAO the NAOs nao.py builds from
    the density (any source); otherwise an NBO key file whose atom-centred
    functions form the basis. Mayer indices are formed in the
    basis as it is. Wiberg and NM indices need an orthonormal basis: NAOs and
    NHOs are; the AO, PNAO and PNHO bases are Loewdin-orthogonalized first.
    In an orthonormal basis Mayer and Wiberg indices coincide.

    Returns {'atom_info', 'basis' (label), 'matrices': {method: (n, n) array},
    'notes': [str]}.
    """
    if key_path is None:
        p_alpha, p_beta, overlap, basis, atom_info = source_matrices(path)
    else:
        p_alpha, p_beta, overlap, basis, atom_info = density_matrices(path, key_path)
    n_atoms = len(atom_info)
    nbas = overlap.shape[0]
    open_shell = p_beta is not p_alpha
    ao_atom = ao_atoms(basis, n_atoms)
    notes = []
    core = source_core_electrons(path, p_alpha + p_beta, overlap, basis, atom_info)

    if basis_path is None:
        kind = label = "AO"
        t_alpha = t_beta = None
        atoms_of = ao_atom
        orthonormal = False
    elif basis_path == COMPUTED_NAO:
        # Built here from the total density (nao.py), the same for both spins.
        from analysis import nao as _nao
        kind, label = "NAOs", COMPUTED_NAO_LABEL
        z = [int(round(float(a[0]))) for a in atom_info]
        t_alpha, atoms_of, _ = _nao.natural_atomic_orbitals(
            p_alpha + p_beta, overlap, basis, z, core)
        t_beta = t_alpha
        orthonormal = True
    else:
        import nbo_read as _nr
        kind = _nr.get_orbital_type_from_extension(basis_path) or "key-file"
        label = f"{kind} ({os.path.basename(basis_path)})"
        if kind not in ATOM_CENTRED_KEY_TYPES:
            raise ValueError(f"The {kind} are not centred on single atoms, so bond indices "
                             "cannot be formed in that basis. Use an atom-centred basis "
                             "such as NAO or NHO.")
        t_alpha = key_basis(basis_path, "alpha", nbas)
        t_beta = key_basis(basis_path, "beta", nbas) if open_shell else t_alpha
        atoms_of = assign_atoms(t_alpha, overlap, ao_atom, n_atoms, name=kind)
        if t_beta is not t_alpha and not np.array_equal(
                assign_atoms(t_beta, overlap, ao_atom, n_atoms, name=kind), atoms_of):
            raise ValueError(f"The alpha and beta {kind} sit on different atoms.")
        orthonormal = is_orthonormal(t_alpha, overlap) and is_orthonormal(t_beta, overlap)
        if not orthonormal and kind in ("NAOs", "NHOs"):
            # These are orthonormal by construction: failing means the AO basis
            # read from the file does not match the one NBO used.
            dev = float(np.abs(t_alpha.T @ overlap @ t_alpha - np.eye(nbas)).max())
            raise ValueError(f"The {kind} are not orthonormal with this file's AO overlap "
                             f"(off by up to {dev:.3g}), so the basis read from the file does "
                             "not match the one NBO used.")

    # Mayer: (P S) in the basis T is T^-1 P S T, for each spin.
    def ps_in(t, p):
        return p @ overlap if t is None else np.linalg.solve(t, p @ overlap @ t)
    ps_alpha = ps_in(t_alpha, p_alpha)
    ps_beta = ps_alpha if not open_shell else ps_in(t_beta, p_beta)
    matrices = {"mayer": mayer_indices(ps_alpha, ps_beta, atoms_of, n_atoms)}

    # Wiberg and NM: the spin densities D = U^T S P S U in orthonormal functions U.
    if orthonormal:
        u_alpha, u_beta = t_alpha, t_beta
    else:
        u_alpha = lowdin_basis(t_alpha, overlap)
        u_beta = u_alpha if t_beta is t_alpha else lowdin_basis(t_beta, overlap)
        notes.append(f"Wiberg and Nalewajski–Mrozek indices are given in the "
                     f"Löwdin-orthogonalized {kind} basis.")
        if kind == "AO":
            notes.append("With many basis functions per atom these run high: an atom's "
                         "density spreads over several functions of one shell, which NM "
                         "counts as one-centre covalency. The NAO basis gives the usual values.")
    d_alpha = u_alpha.T @ overlap @ p_alpha @ overlap @ u_alpha
    d_beta = d_alpha if not open_shell else u_beta.T @ overlap @ p_beta @ overlap @ u_beta
    matrices["wiberg"] = wiberg_indices(d_alpha, d_beta, atoms_of, n_atoms)
    try:
        prom_alpha, prom_beta, prom_notes = _promolecule(
            path, kind, basis_path, u_alpha, u_beta, d_alpha, d_beta,
            overlap, basis, atoms_of, atom_info, core)
        notes += prom_notes
        matrices["nm"] = nm_indices(d_alpha, d_beta, prom_alpha, prom_beta, atoms_of, n_atoms)
    except ValueError as e:
        notes.append(f"Nalewajski-Mrozek indices are not available: {e}")
    return {"atom_info": atom_info, "basis": label, "matrices": matrices, "notes": notes}


def bond_list(matrix, threshold=DEFAULT_THRESHOLD):
    """[(i, j, order), ...] for atom pairs i < j (1-based) with order >= threshold, strongest first."""
    n = matrix.shape[0]
    i, j = np.triu_indices(n, k=1)
    keep = matrix[i, j] >= threshold
    pairs = [(int(a) + 1, int(b) + 1, float(matrix[a, b]))
             for a, b in zip(i[keep], j[keep])]
    return sorted(pairs, key=lambda t: -t[2])


def bond_order_report(matrix, symbols, method="mayer", threshold=DEFAULT_THRESHOLD, basis="AO"):
    """Plain-text listing of the bonds above threshold, then each atom's total."""
    lines = [f"{METHOD_LABELS.get(method, method)} bond indices, {basis} basis (>= {threshold:g})", ""]
    bonds = bond_list(matrix, threshold)
    if not bonds:
        lines.append("  (none)")
    for i, j, order in bonds:
        lines.append(f"  {symbols[i - 1]:>2s}{i:<3d} - {symbols[j - 1]:>2s}{j:<3d} {order:8.4f}")
    lines += ["", "Atom totals (valence):"]
    for a in range(matrix.shape[0]):
        lines.append(f"  {symbols[a]:>2s}{a + 1:<3d} {matrix[a, a]:8.4f}")
    return "\n".join(lines)
