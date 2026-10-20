"""The basis and orbital metadata attached to computed cubes (source_details),
and the population analysis built from it."""
import numpy as np
import os
from collections import defaultdict
from PyQt5.QtCore import QThread, pyqtSignal
from elements import ELEMENT_DATA


def _fmt_float_list(values, precision=6):
    if values is None:
        return ""
    return " ".join(f"{float(v):.{precision}g}" for v in values)


def _serialise_atom_info(atom_info):
    rows = []
    for atom in atom_info or []:
        rows.append([
            int(round(float(atom[0]))),
            float(atom[1]),
            float(atom[2]),
            float(atom[3]),
        ])
    return rows


def _serialise_basis_functions(basis, atom_info):
    rows = []
    atom_z_map = {}
    if atom_info is not None:
        atom_z_map = {
            idx + 1: int(round(float(atom[0])))
            for idx, atom in enumerate(atom_info)
        }
    for bf in basis:
        center_idx = int(bf.get("CENTER", 0))
        rows.append({
            "N": int(bf.get("N", 0)),
            "CENTER": center_idx,
            "LABEL": int(bf.get("LABEL", 0)),
            "ATOM_Z": atom_z_map.get(center_idx, ""),
            "shell_num": int(bf.get("shell_num", 0)),
            "type": str(bf.get("type", "")),
            "orb_val": str(bf.get("orb_val", "")),
            "n_prim": len(bf.get("exps", [])),
            "exps": [float(x) for x in bf.get("exps", [])],
            "coeffs": [float(x) for x in bf.get("coeffs", [])],
            "xcenter": float(bf.get("xcenter", 0.0)),
            "ycenter": float(bf.get("ycenter", 0.0)),
            "zcenter": float(bf.get("zcenter", 0.0)),
        })
    return rows


def _recognize_source_type(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".cube":
        return "cube"
    if ext in {".47", ".31"}:
        return "nbo"
    if ext in {".fchk", ".fck"}:
        return "fchk"
    if ext == ".molden":
        return "molden"
    return None


def _source_type_label(kind):
    return {
        "cube": "Cube",
        "nbo": "NBO Basis",
        "fchk": "Gaussian Checkpoint",
        "molden": "Molden",
    }.get(kind, "Unknown")


def _deserialise_atom_info(rows):
    atom_info = []
    for atom in rows or []:
        if len(atom) < 4:
            continue
        atom_info.append((
            int(round(float(atom[0]))),
            float(atom[1]),
            float(atom[2]),
            float(atom[3]),
        ))
    return atom_info


def _deserialise_basis_functions(rows):
    basis = []
    for row in rows or []:
        basis.append({
            "N": int(row.get("N", 0)),
            "CENTER": int(row.get("CENTER", 0)),
            "LABEL": int(row.get("LABEL", 0)),
            "shell_num": int(row.get("shell_num", 0)),
            "type": str(row.get("type", "")),
            "orb_val": str(row.get("orb_val", "")),
            "exps": [float(x) for x in row.get("exps", [])],
            "coeffs": [float(x) for x in row.get("coeffs", [])],
            "xcenter": float(row.get("xcenter", 0.0)),
            "ycenter": float(row.get("ycenter", 0.0)),
            "zcenter": float(row.get("zcenter", 0.0)),
        })
    return basis


def _build_basis_atom_ranges(basis):
    """
    Group basis-function indices by their real CENTER (atom number).

    Some sources (e.g. Molcas-generated NBO files) do not list all of an
    atom's basis functions as one contiguous run -- extra shells for an
    atom can appear later, interleaved with other atoms' shells. Grouping
    by the actual CENTER value (rather than by contiguous-run position)
    keeps every basis function attributed to its real atom instead of
    fragmenting one atom into several phantom "atoms".
    """
    atom_indices = defaultdict(list)
    for idx, bf in enumerate(basis):
        atom_indices[int(bf.get("CENTER", 0))].append(idx)
    return atom_indices


def _get_angmom_ranges(basis):
    atom_angmom_ranges = {}
    for index, info in enumerate(basis, start=0):
        center = int(info.get("CENTER", 0))
        orb_type = str(info.get("type", "")).upper()
        if orb_type.startswith("S"):
            angmom = "S"
        elif orb_type.startswith("P"):
            angmom = "P"
        elif orb_type.startswith("D"):
            angmom = "D"
        elif orb_type.startswith("F"):
            angmom = "F"
        elif orb_type.startswith("G"):
            angmom = "G"
        elif orb_type.startswith("H"):
            angmom = "H"
        elif orb_type.startswith("I"):
            angmom = "I"
        elif orb_type.startswith("J"):
            angmom = "J"
        else:
            continue
        atom_angmom_ranges.setdefault(center, {}).setdefault(angmom, []).append(index)
    return atom_angmom_ranges


def _atom_symbol_map(atom_info):
    # Reuses ELEMENT_DATA (all 118 elements) as the
    # single source of truth for symbols, instead of keeping a second,
    # shorter periodic-table list in sync by hand.
    mapping = {}
    for idx, atom in enumerate(atom_info or [], start=1):
        z = int(round(float(atom[0])))
        element = ELEMENT_DATA.get(z)
        mapping[idx] = element[0] if element else f"Z{z}"
    return mapping


def _compute_basis_overlap(basis):
    from overlap_matrix import get_overlap_matrix as getSmat
    from bas_dict import dict_keys
    return getSmat(
        basis, dict_keys,
        normalize_primitives=False,
        diagonal_only=False
    )


def _format_hybrid_summary(angmom_dict):
    angmom_order = ['S', 'P', 'D', 'F', 'G', 'H']
    parts = []
    for am in angmom_order:
        val = angmom_dict.get(am, 0.0)
        if val > 0.1:  # Show if > 0.1%
            parts.append(f"{am.lower()}({val:5.1f}%)")
    return " ".join(parts)


def _population_report_text(population):
    lines = [
        "Population Analysis:",
        " NLMO / Occupancy / Energy / Atomic Hybrid Contributions",
        " " + "-" * 79,
        "",
    ]
    fallback = population.get("basis_fallback")
    if fallback:
        lines[1:1] = [f" AO basis: {fallback['requested']} could not be used, "
                      f"{fallback['problem']}."]

    for orb in population.get("orbitals", []):
        occ = orb.get("occupation")
        occ_str = f"{occ:.5f}" if occ is not None else "nan"
        energy = orb.get("energy")
        energy_str = f"{energy:.7f}" if energy is not None else "nan"
        lines.append(
            f"  {int(orb.get('index', 0)):3d}. ({occ_str})  {energy_str}"
        )

        for contrib in orb.get("contribs", []):
            pct_total = contrib.get("percent", 0.0)
            if pct_total < 0.1:
                continue
            sym = contrib.get("symbol", "??")
            atom = contrib.get("atom", "")
            hybrid = contrib.get("hybrid", "")
            lines.append(
                f"  {' ':>26}{pct_total:9.3f}%  {sym:>2s} {atom:<3d} {hybrid}"
            )
        lines.append("")

    lines.append(" " + "-" * 79)
    lines.append("")
    lines.append("Total weighted contribution per atom:")
    for row in population.get("atom_totals", []):
        lines.append(
            f"  {row.get('symbol', '??'):>2s} {int(row.get('atom', 0)):>3d}: "
            f"{float(row.get('weighted_electrons', 0.0)):.3f}"
        )
    lines.append("")
    lines.append(
        f"Total electrons from population analysis: "
        f"{population.get('total_electrons', 0.0):.6f}"
    )
    return "\n".join(lines)


def _population_orbital_energies(c, fock, energies, nloc):
    """Orbital energies for the population report: from F, or given, or NaN."""
    if fock is not None:
        return np.diag(c.T @ fock @ c)
    if energies is not None:
        return np.asarray(energies, dtype=float)
    return np.full(nloc, np.nan)


def _population_occupations(orb_occ, nloc):
    """Occupations as a 1-D float array; a density matrix is reduced to its diagonal."""
    if orb_occ is None:
        return np.full(nloc, np.nan)
    occ = np.asarray(orb_occ)
    if occ.ndim == 2:
        occ = np.diag(occ)
    return occ.astype(float)


def _atom_angmom_contribs(c, sc, col, indices_by_angmom):
    """
    Per-angular-momentum share of one atom's population on one orbital,
    expressed as percentages of the atom's total absolute contribution.
    """
    contribs = {}
    abs_total = 0.0
    for angmom, indices in indices_by_angmom.items():
        qas_ang = 0.0
        for u in indices:
            qas_ang += c[u, col] * sc[u, col]
        contribs[angmom] = abs(qas_ang)
        abs_total += abs(qas_ang)
    if abs_total > 1.0e-8:
        for angmom in contribs:
            contribs[angmom] = 100.0 * contribs[angmom] / abs_total
    return contribs


def _atom_population_contribs(c, sc, col, atom_ranges, atom_angmom_ranges):
    """
    Mulliken-style population of each atom on one orbital.

    Returns (atom_contribs, pairs) where pairs is [(atom, qas), ...] for the
    atoms whose contribution clears 1e-8.
    """
    atom_contribs = {}
    pairs = []
    for a in sorted(atom_ranges.keys()):
        qas = 0.0
        for u in atom_ranges[a]:
            qas += c[u, col] * sc[u, col]
        if abs(qas) <= 1.0e-8:
            continue
        angmom_contribs = _atom_angmom_contribs(
            c, sc, col, atom_angmom_ranges.get(a, {}))
        angmom_contribs['total'] = qas
        atom_contribs[a] = angmom_contribs
        pairs.append((a, qas))
    return atom_contribs, pairs


def _electron_distribution(pairs):
    """
    Turn [(atom, qas), ...] into [(atom, electrons, percent), ...] ordered by
    atom number, along with the electron total.

    Negative populations are clipped to zero here -- only when forming the
    percentage distribution, as the original algorithm did.
    """
    non_negative = sorted(((a, max(0, qas)) for a, qas in pairs),
                          key=lambda t: t[0])
    total = sum(t[1] for t in non_negative)
    return [(a, count, (count / total) * 100 if total > 0 else 0)
            for a, count in non_negative], total


def _orbital_contributions(electron_dist, atom_contribs, atom_symbols):
    """Build the per-atom contribution records and the one-line summary parts."""
    contribs = []
    summary_parts = []
    for a, _count, perc in electron_dist:
        if perc <= 0.01:
            continue
        sym = atom_symbols.get(a, f"A{a}")
        angmom_dict = atom_contribs[a].copy()
        angmom_dict.pop('total', None)
        hybrid = _format_hybrid_summary(angmom_dict)
        contribs.append({
            "atom": a,
            "symbol": sym,
            "percent": perc,
            "hybrid": hybrid,
            "angmoms": angmom_dict,
        })
        summary_parts.append(f"{sym}{a} {perc:.1f}% {hybrid}".strip())
    return contribs, summary_parts


def _population_analysis_data(c, s, basis, atom_info, fock=None, orb_occ=None, energies=None,
                              indices=None):
    # Adapted from the provided population_analy algorithm.  Atom percentages
    # come from signed Mulliken-style qas values; negative atom populations are
    # clipped only when building the final percentage distribution.
    #
    # Column j of c is orbital indices[j] (default j + 1); orb_occ and energies
    # are per column. Entries carry that index, so a subset of orbitals (e.g.
    # localized orbitals 3 and 7) is still found by its own number.
    atom_angmom_ranges = _get_angmom_ranges(basis)
    atom_ranges = _build_basis_atom_ranges(basis)
    atom_symbols = _atom_symbol_map(atom_info)
    nloc = c.shape[1]
    if indices is None:
        indices = range(1, nloc + 1)
    indices = [int(i) for i in indices]

    orb_energ = _population_orbital_energies(c, fock, energies, nloc)
    occ = _population_occupations(orb_occ, nloc)
    sc = s @ c

    orbitals = []
    atom_total_contrib = defaultdict(float)

    for col, s_idx in enumerate(indices):
        atom_contribs, pairs = _atom_population_contribs(
            c, sc, col, atom_ranges, atom_angmom_ranges)
        electron_dist, total = _electron_distribution(pairs)

        eval_energy = orb_energ[col] if col < len(orb_energ) else np.nan
        eval_occ = occ[col] if col < len(occ) else np.nan

        contribs, summary_parts = _orbital_contributions(
            electron_dist, atom_contribs, atom_symbols)

        dominant = max(contribs, key=lambda x: x['percent']) if contribs else None
        dom_atom = dominant['atom'] if dominant else None
        dom_total = dominant['percent'] if dominant else 0.0
        dom_sym = atom_symbols.get(dom_atom, f"A{dom_atom}") if dom_atom else ""

        orbitals.append({
            "index": s_idx,
            "energy": float(eval_energy) if np.isfinite(eval_energy) else None,
            "occupation": float(eval_occ) if np.isfinite(eval_occ) else None,
            "dominant_atom": dom_atom,
            "dominant_label": f"{dom_sym} {dom_atom}" if dom_atom else "",
            "dominant_percent": dom_total,
            "contribs": contribs,
            "summary": " | ".join(summary_parts),
        })

        if np.isfinite(eval_occ) and total > 0:
            for a, _, perc in electron_dist:
                atom_total_contrib[a] += (perc / 100.0) * eval_occ

    totals = [{
        "atom": atom,
        "symbol": atom_symbols.get(atom, f"A{atom}"),
        "weighted_electrons": atom_total_contrib.get(atom, 0.0),
    } for atom in sorted(atom_symbols)]

    return {
        "orbitals": orbitals,
        "atom_totals": totals,
        "total_electrons": float(sum(atom_total_contrib.values())),
    }


def _per_orbital(values, orbital_indices):
    """
    Entries of a per-orbital array (or a density matrix's diagonal) for the
    given 1-based orbital indices, NaN where missing; None stays None.
    """
    if values is None:
        return None
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 2:
        arr = np.diag(arr)
    return np.array([arr[i - 1] if 0 < i <= len(arr) else np.nan for i in orbital_indices])


def _build_source_details(source_type, source_path, spin,
                          basis, atom_info, orbital_indices, cmos,
                          energies=None, occupations=None,
                          overlap=None, fock=None,
                          context=None, precompute_population=True):
    """
    The source_details dict attached to computed cubes. energies and
    occupations are indexed by orbital number (entry i - 1 is orbital i).
    With an overlap matrix and precompute_population, the AO-basis population
    analysis of these orbitals is included; otherwise it is computed when
    population info is first shown (where NBO sources offer a choice of basis).
    """
    basis_rows = _serialise_basis_functions(basis, atom_info)
    orbitals = []
    base = os.path.splitext(os.path.basename(source_path))[0]
    for idx, cmo in zip(orbital_indices, cmos):
        energy = None
        occupation = None
        if energies is not None and idx - 1 < len(energies):
            energy = float(energies[idx - 1])
        if occupations is not None and idx - 1 < len(occupations):
            occupation = float(occupations[idx - 1])
        orbitals.append({
            "index": int(idx),
            "label": f"{base}-{idx}",
            "energy": energy,
            "occupation": occupation,
            "coefficients": [float(x) for x in np.asarray(cmo).tolist()],
        })
    population = None
    try:
        if precompute_population and overlap is not None and cmos:
            cmat = np.column_stack(cmos)
            population = _population_analysis_data(
                cmat, overlap, basis, atom_info, fock=fock,
                orb_occ=_per_orbital(occupations, orbital_indices),
                energies=_per_orbital(energies, orbital_indices),
                indices=orbital_indices,
            )
    except Exception:
        population = None

    details = {
        "source_type": source_type,
        "source_path": source_path,
        "spin": spin,
        "atom_info": _serialise_atom_info(atom_info),
        "basis_functions": basis_rows,
        "orbitals": orbitals,
        "population_analysis": population,
        **(context or {}),
    }
    if population is not None:
        details["population_basis"] = "AO"
        details["population_basis_label"] = "AO"
    return details


def _nbo_overlap_candidate_paths(details):
    """
    .47 files that might carry the AO overlap for this source, most specific
    first and de-duplicated.
    """
    candidates = []
    basis_source_path = details.get("basis_source_path")
    key_path = details.get("source_path")
    if basis_source_path:
        candidates.append(basis_source_path)
    if key_path:
        candidates.append(os.path.splitext(key_path)[0] + ".47")

    resolved = []
    seen = set()
    for candidate in candidates:
        if not candidate:
            continue
        candidate = os.path.abspath(candidate)
        if candidate in seen or not os.path.exists(candidate):
            continue
        seen.add(candidate)
        if candidate.lower().endswith(".47"):
            resolved.append(candidate)
    return resolved


def _overlap_from_nbo_47(candidate, basis_size):
    """
    AO overlap from one .47 file: its own $OVERLAP block when usable, else the
    analytically-integrated overlap.

    The fallback is cached per file, so it does not redo the integration on
    every population-analysis request (nbo_read.get_ao_overlap_matrix is the
    same cache localization uses for this file).
    """
    import nbo_read as _nr
    _, matrices = _nr.process_47_file(candidate, basis_size)
    overlap = matrices.get("OVERLAP")
    if overlap is not None:
        overlap = np.asarray(overlap, dtype=float)
        if overlap.shape == (basis_size, basis_size):
            return overlap

    overlap = _nr.get_ao_overlap_matrix(candidate)
    if overlap.shape == (basis_size, basis_size):
        return overlap
    return None


def _overlap_from_source_file(source_type, source_path, basis_size):
    """AO overlap computed by the reader that owns this source format."""
    if source_type == "fchk":
        import fchk_read as _fr
        overlap = _fr.get_ao_overlap_matrix(source_path)
    elif source_type == "molden":
        import read_molden as _mr
        overlap = _mr.get_ao_overlap_matrix(source_path)
    else:
        return None
    if overlap is None:
        return None
    overlap = np.asarray(overlap, dtype=float)
    return overlap if overlap.shape == (basis_size, basis_size) else None


def _load_overlap_for_details(details, basis_size):
    source_type = str(details.get("source_type", "")).lower()

    if source_type == "nbo":
        try:
            for candidate in _nbo_overlap_candidate_paths(details):
                overlap = _overlap_from_nbo_47(candidate, basis_size)
                if overlap is not None:
                    return overlap
        except Exception:
            pass

    source_path = details.get("source_path")
    if source_path and os.path.exists(source_path):
        try:
            overlap = _overlap_from_source_file(
                source_type, source_path, basis_size)
            if overlap is not None:
                return overlap
        except Exception:
            pass

    # Compute overlap from basis functions for all source types
    basis = _deserialise_basis_functions(details.get("basis_functions"))
    return _compute_basis_overlap(basis)


def _load_all_cmos(source_type, source_path, orbital_indices, spin):
    """Every AO coefficient vector for this source, occupied and virtual alike."""
    if source_type == "nbo":
        import nbo_read as _nr
        return _nr.load_cmos_headless(source_path, orbital_indices, spin)
    if source_type == "fchk":
        import fchk_read as _fr
        return _fr.load_cmos_from_fchk(source_path, orbital_indices, spin)
    if source_type == "molden":
        import read_molden as _mr
        return _mr.load_cmos_from_molden(source_path, orbital_indices, spin)
    return None


def _alpha_energies_occupations(source_type, source_path, basis_source_path):
    """Alpha-spin energies and occupations, or (None, None) for an unknown source."""
    if source_type == "nbo":
        import nbo_read as _nr
        ene, occ, _, _ = _nr.get_orbital_energies_and_occupations(
            source_path, basis_source_path)
    elif source_type == "fchk":
        import fchk_read as _fr
        ene, occ, _, _ = _fr.get_orbital_energies_and_occupations_fchk(source_path)
    elif source_type == "molden":
        import read_molden as _mr
        ene, occ, _, _ = _mr.get_orbital_energies_and_occupations_molden(source_path)
    else:
        return None, None
    return ene, occ


def _energies_and_occupations_for_details(details, source_type, source_path, nbas):
    """
    Energies and occupations for all nbas orbitals: read from the source where
    possible, then overridden by anything the details dict already carries.
    Missing values stay NaN.
    """
    energies = np.full(nbas, np.nan)
    occupations = np.full(nbas, np.nan)
    try:
        ene, occ = _alpha_energies_occupations(
            source_type, source_path, details.get("basis_source_path"))
        if ene is not None:
            energies = np.asarray(ene, dtype=float).copy()
        if occ is not None:
            occupations = np.asarray(occ, dtype=float).copy()
    except Exception:
        pass

    orb_dict = {orb.get("index"): orb for orb in (details.get("orbitals") or [])}
    for idx in range(1, nbas + 1):
        orb = orb_dict.get(idx)
        if orb is None:
            continue
        if orb.get("energy") is not None:
            energies[idx - 1] = orb.get("energy")
        if orb.get("occupation") is not None:
            occupations[idx - 1] = orb.get("occupation")
    return energies, occupations


def _resolve_transform_key_path(basis):
    """The NBO key file to transform into, or None to stay in the AO basis."""
    if isinstance(basis, dict):
        return basis.get("key_path")
    if isinstance(basis, str) and basis.startswith("key:"):
        return basis[4:]
    return None


# A key-file basis is usable when its functions are normalized in the AO
# metric: diag(T^T S T) = 1. That holds for orthonormal sets (NAO, NBO, NLMO,
# MO, NO) and pre-orthogonal ones (PNAO, PNHO, PNBO, PNLMO) alike, to within
# 3e-5 in the test files; a file that only happens to parse to the right size
# (a .wfx did) is off by orders of magnitude.
KEY_BASIS_NORM_TOLERANCE = 1e-3


def _transform_to_key_basis(cmat, overlap, transform_key_path, spin, nbas):
    """
    Re-express coefficients and overlap in an NBO key-file basis.

    Returns (cmat, overlap, problem). problem is None on success; otherwise it
    says why the file could not be used (it does not load, has the wrong
    size, or does not hold a normalized basis), and cmat and overlap come
    back unchanged, in the AO basis.
    """
    import nbo_read as _nr
    try:
        transmat = np.asarray(
            _nr.load_transformation_matrix(transform_key_path, spin),
            dtype=float).T
    except Exception as e:
        return cmat, overlap, f"it does not hold a basis transformation ({e})"
    if transmat.shape != (nbas, nbas):
        return cmat, overlap, (f"its matrix is {transmat.shape[0]} x {transmat.shape[1]}, "
                               f"the AO basis has {nbas} functions")
    key_overlap = transmat.T @ overlap @ transmat
    norm_error = np.abs(np.diag(key_overlap) - 1.0).max() if np.isfinite(key_overlap).all() else np.inf
    if not norm_error <= KEY_BASIS_NORM_TOLERANCE:
        return cmat, overlap, ("its functions are not normalized in the AO basis "
                               f"(off by up to {norm_error:.3g}), so it is not a basis transformation")
    try:
        return np.linalg.inv(transmat) @ cmat, key_overlap, None
    except np.linalg.LinAlgError as e:
        return cmat, overlap, f"its matrix cannot be inverted ({e})"


def _apply_key_basis(cmat, overlap, transform_key_path, spin, nbas):
    """
    _transform_to_key_basis plus a record of what happened, for the result:
    (cmat, overlap, basis_note), where basis_note is None on success or
    {'requested': file name, 'problem': why} after falling back to AO.
    """
    cmat, overlap, problem = _transform_to_key_basis(
        cmat, overlap, transform_key_path, spin, nbas)
    if problem is None:
        return cmat, overlap, None
    name = os.path.basename(transform_key_path)
    print(f"Population analysis: {name} could not be used, {problem}; using the AO basis.")
    return cmat, overlap, {"requested": name, "problem": problem}


def _with_basis_note(population, basis_note):
    """Attach a fallback note (see _apply_key_basis) to a population result."""
    if population is not None and basis_note is not None:
        population["basis_fallback"] = basis_note
    return population


def _localized_population_analysis(details, basis, basis_functions, atom_info):
    """
    Population analysis of the localized orbitals a details dict carries.
    They exist only as the coefficients stored with them (the source file
    holds the canonical MOs), so those are analysed, under their own numbers.
    """
    orbitals = details.get("orbitals") or []
    if not orbitals:
        return None
    nbas = len(basis_functions)
    cmat = np.column_stack([np.asarray(o["coefficients"], dtype=float) for o in orbitals])

    def values(key):
        return np.array([np.nan if o.get(key) is None else float(o[key]) for o in orbitals])

    # The label base in source_path is not a file; the overlap comes from the
    # source the orbitals were localized from.
    overlap = _load_overlap_for_details(
        {**details, "source_path": details.get("basis_source_path")}, nbas)
    transform_key_path = _resolve_transform_key_path(basis)
    basis_note = None
    if transform_key_path and str(details.get("source_type", "")).lower() == "nbo":
        cmat, overlap, basis_note = _apply_key_basis(
            cmat, overlap, transform_key_path, details.get("spin") or "alpha", nbas)
    return _with_basis_note(_population_analysis_data(
        cmat, overlap, basis_functions, atom_info,
        orb_occ=values("occupation"), energies=values("energy"),
        indices=[int(o["index"]) for o in orbitals]), basis_note)


def _compute_population_analysis_from_details(details, basis="AO"):
    if not details:
        return None

    basis_functions = _deserialise_basis_functions(details.get("basis_functions"))
    atom_info = _deserialise_atom_info(details.get("atom_info"))
    if not basis_functions or not atom_info:
        return None
    if details.get("localization"):
        return _localized_population_analysis(details, basis, basis_functions, atom_info)

    # Load all orbitals, including unoccupied
    nbas = len(basis_functions)
    orbital_indices = list(range(1, nbas + 1))
    source_type = str(details.get("source_type", "")).lower()
    source_path = details.get("source_path")
    spin = details.get("spin", "alpha")

    try:
        cmos = _load_all_cmos(source_type, source_path, orbital_indices, spin)
    except Exception as e:
        print(f"Failed to load CMOs: {e}")
        return None
    if cmos is None:
        return None

    energies, occupations = _energies_and_occupations_for_details(
        details, source_type, source_path, nbas)

    overlap = _load_overlap_for_details(details, nbas)
    cmat = np.column_stack(cmos)

    # Transform to selected NBO-key basis if requested.  AO remains the default
    # because S and the initially loaded coefficients are in the AO basis.
    transform_key_path = _resolve_transform_key_path(basis)
    basis_note = None
    if transform_key_path and source_type == "nbo":
        cmat, overlap, basis_note = _apply_key_basis(
            cmat, overlap, transform_key_path,
            details.get("spin") or "alpha", nbas)

    return _with_basis_note(_population_analysis_data(
        cmat,
        overlap,
        basis_functions,
        atom_info,
        fock=None,
        orb_occ=occupations,
        energies=energies,
    ), basis_note)


class _PopulationAnalysisThread(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, details, basis="AO", parent=None):
        super().__init__(parent)
        details = details or {}
        self.details = {
            "source_type": details.get("source_type"),
            "source_path": details.get("source_path"),
            "spin": details.get("spin"),
            "basis_source_path": details.get("basis_source_path"),
            "atom_info": list(details.get("atom_info") or []),
            "basis_functions": list(details.get("basis_functions") or []),
            "orbitals": list(details.get("orbitals") or []),
            "localization": details.get("localization"),
        }
        self.basis = basis

    def run(self):
        try:
            population = _compute_population_analysis_from_details(self.details, self.basis)
            self.finished.emit(population)
        except Exception:
            import traceback
            self.error.emit(traceback.format_exc())
