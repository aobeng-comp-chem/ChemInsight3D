"""
Bond indices (bond_orders.py): Mayer in the AO basis, Wiberg and
Nalewajski-Mrozek in NBO bases.

References for Fe(CO)5 (test_files/closed-shell/cfour, skipped when missing):
  - AO Mayer: Molden2AIM's MOLDEN_wbo.out (which calls them "generalized
    Wiberg bond order indices"), the same from fchk, Molden and NBO input;
  - NAO Wiberg: NBO 7's "Wiberg bond index matrix in the NAO basis"
    (MOLDEN.47.nbo7.out);
  - NAO Nalewajski-Mrozek: the author's nbotools (bond_indices.py) run on the
    same files.
"""
import os
import re
import unittest

import numpy as np

from analysis import bond_orders as bo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFOUR = os.path.join(ROOT, "test_files", "closed-shell", "cfour", "MOLDEN")
FECO5_SOURCES = {
    "molden": CFOUR + "_new.molden",
    "nbo": CFOUR + ".47",
    "fchk": os.path.join(ROOT, "test_files", "closed-shell", "gaussian", "feco5-hf.fchk"),
}
WATER_TRIPLET_47 = os.path.join(ROOT, "test_files", "open", "water-b3lpy-def2tzvp-nbo.47")

# Lower triangle of MOLDEN_wbo.out, atoms Fe1, (C, O) x 5. The fchk is in a
# different orientation but the same atom order, so it gives the same numbers.
FECO5_MAYER_LOWER = [
    [4.9885],
    [0.7824, 3.2590],
    [0.0717, 2.3771, 2.4694],
    [0.9921, 0.0129, 0.0060, 3.4197],
    [0.1013, 0.0006, 0.0011, 2.3245, 2.4357],
    [0.9921, 0.0129, 0.0060, 0.0309, 0.0018, 3.4197],
    [0.1013, 0.0006, 0.0011, 0.0018, 0.0015, 2.3245, 2.4357],
    [0.9921, 0.0129, 0.0060, 0.0309, 0.0018, 0.0309, 0.0018, 3.4197],
    [0.1013, 0.0006, 0.0011, 0.0018, 0.0015, 0.0018, 0.0015, 2.3245, 2.4357],
    [0.7824, 0.0600, -0.0009, 0.0129, 0.0006, 0.0129, 0.0006, 0.0129, 0.0006, 3.2590],
    [0.0717, -0.0009, 0.0001, 0.0060, 0.0011, 0.0060, 0.0011, 0.0060, 0.0011, 2.3771, 2.4694],
]
# NBO 7, Wiberg bond index matrix in the NAO basis: Fe row, and the C2 and C4 rows.
NBO7_WIBERG_ROWS = {
    0: [0.0000, 0.5868, 0.0481, 0.5272, 0.0625, 0.5272, 0.0625, 0.5272, 0.0625, 0.5868, 0.0481],
    1: [0.5868, 0.0000, 2.1083, 0.0948, 0.0123, 0.0948, 0.0123, 0.0948, 0.0123, 0.1185, 0.0025],
    3: [0.5272, 0.0948, 0.0186, 0.0000, 2.0646, 0.1074, 0.0139, 0.1074, 0.0139, 0.0948, 0.0186],
}
NBO7_WIBERG_FE_TOTAL = 3.0389
# nbotools, Nalewajski-Mrozek indices above 0.2.
NBOTOOLS_NM = {(0, 1): 0.9817, (0, 3): 0.8912, (0, 5): 0.8912, (0, 7): 0.8912, (0, 9): 0.9817,
               (1, 2): 2.4584, (3, 4): 2.4751, (5, 6): 2.4751, (7, 8): 2.4751, (9, 10): 2.4584}


def feco5_reference():
    n = len(FECO5_MAYER_LOWER)
    ref = np.zeros((n, n))
    for i, row in enumerate(FECO5_MAYER_LOWER):
        ref[i, :len(row)] = row
    return ref + np.tril(ref, -1).T


def random_system(rng, per_atom, n_alpha, n_beta):
    """Random positive-definite S, orbitals orthonormal in it, and spin densities."""
    nbas = sum(per_atom)
    a = rng.normal(size=(nbas, nbas))
    s = a @ a.T / nbas + np.eye(nbas)
    d = np.sqrt(np.diag(s))
    s = s / np.outer(d, d)
    vals, vecs = np.linalg.eigh(s)
    q, _ = np.linalg.qr(rng.normal(size=(nbas, nbas)))
    c = (vecs / np.sqrt(vals)) @ vecs.T @ q
    return s, c[:, :n_alpha] @ c[:, :n_alpha].T, c[:, :n_beta] @ c[:, :n_beta].T


def nm_loops(d_alpha, d_beta, prom_a, prom_b, ranges, open_shell):
    """nbotools' NM routine, loop for loop (closed shell: d_alpha is the total density)."""
    atoms = list(ranges)
    if open_shell:
        da, db, ra, rb, f = d_alpha, d_beta, d_alpha, d_beta, 2
    else:
        da, db, ra, rb, f = d_alpha, 0 * d_alpha, 0.5 * d_alpha, 0.5 * d_alpha, 1
    ion = {A: sum(ra[a, a] * (ra[a, a] - prom_a[a]) + rb[a, a] * (rb[a, a] - prom_b[a])
                  for a in ranges[A]) for A in atoms}
    cov = {A: f * sum(da[a, b] ** 2 + db[a, b] ** 2 for a in ranges[A] for b in ranges[A] if a < b)
           for A in atoms}
    two = {}
    tot = {A: 0.0 for A in atoms}
    for i, A in enumerate(atoms):
        for B in atoms[i + 1:]:
            v = f * sum(da[a, b] ** 2 + db[a, b] ** 2 for a in ranges[A] for b in ranges[B])
            two[(A, B)] = v
            tot[A] += v
            tot[B] += v
    return {(A, B): v + v / tot[A] * (ion[A] + cov[A]) + v / tot[B] * (ion[B] + cov[B])
            for (A, B), v in two.items()}


class FormulaTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.per_atom = [4, 3, 2]
        self.atoms_of = np.repeat(np.arange(3), self.per_atom)

    def test_closed_shell_mayer_is_sum_of_ps_products(self):
        s, p_half, _ = random_system(self.rng, self.per_atom, 3, 3)
        ps = 2 * p_half @ s
        g = bo.atom_projector(self.atoms_of, 3)
        expected = g @ (ps * ps.T) @ g.T
        got = bo.mayer_indices(p_half @ s, p_half @ s, self.atoms_of, 3)
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            self.assertAlmostEqual(got[i, j], expected[i, j], places=12)

    def test_mayer_in_an_orthonormal_basis_is_wiberg(self):
        q, _ = np.linalg.qr(self.rng.normal(size=(9, 9)))
        pa, pb = q[:, :4] @ q[:, :4].T, q[:, :2] @ q[:, :2].T
        np.testing.assert_allclose(bo.wiberg_indices(pa, pb, self.atoms_of, 3),
                                   bo.mayer_indices(pa, pb, self.atoms_of, 3), atol=1e-12)

    def test_symmetric_with_atom_totals_on_the_diagonal(self):
        s, pa, pb = random_system(self.rng, self.per_atom, 4, 2)
        for m in (bo.mayer_indices(pa @ s, pb @ s, self.atoms_of, 3),
                  bo.wiberg_indices(pa, pb, self.atoms_of, 3)):
            np.testing.assert_allclose(m, m.T, atol=1e-12)
            np.testing.assert_allclose(np.diag(m), (m - np.diag(np.diag(m))).sum(axis=1), atol=1e-12)

    def test_nm_matches_the_nbotools_loops(self):
        ranges = {0: range(0, 4), 1: range(4, 7), 2: range(7, 9)}
        q, _ = np.linalg.qr(self.rng.normal(size=(9, 9)))
        prom_a = self.rng.uniform(0, 1, 9)
        prom_b = self.rng.uniform(0, 1, 9)
        for open_shell in (False, True):
            da, db = q[:, :4] @ q[:, :4].T, q[:, :2] @ q[:, :2].T
            if not open_shell:
                db = da
            got = bo.nm_indices(da, db, prom_a, prom_b, self.atoms_of, 3)
            ref = nm_loops(da + db if not open_shell else da, db, prom_a, prom_b, ranges, open_shell)
            for (a, b), v in ref.items():
                self.assertAlmostEqual(got[a, b], v, places=10, msg=(open_shell, a, b))

    def test_bond_list_and_report(self):
        m = np.array([[0, 0.5, 0.05, 1.9], [0.5, 0, 0.2, 0], [0.05, 0.2, 0, 0], [1.9, 0, 0, 0]], float)
        self.assertEqual(bo.bond_list(m, 0.1), [(1, 4, 1.9), (1, 2, 0.5), (2, 3, 0.2)])
        text = bo.bond_order_report(bo._with_totals(m), ["C", "O", "H", "N"], "wiberg", basis="NAOs")
        self.assertIn("Wiberg bond indices, NAOs basis", text)
        self.assertIn("C1   -  N4", text)

    def test_bad_atoms_are_rejected(self):
        with self.assertRaises(ValueError):
            bo.atom_projector([0, 3], 2)
        with self.assertRaises(ValueError):
            bo.ao_atoms([{"CENTER": 3}], 2)


class ConfigurationTests(unittest.TestCase):
    def test_carbon_and_iron(self):
        alpha, beta = bo.atom_configuration(6)                  # 4 alpha, 2 beta
        self.assertEqual(alpha[(1, 0)], 1.0)
        self.assertAlmostEqual(alpha[(2, 1)], 2 / 3)
        self.assertEqual(beta, {(1, 0): 1.0, (2, 0): 1.0})
        alpha, beta = bo.atom_configuration(26)                 # 15 alpha, 11 beta
        self.assertEqual(alpha[(3, 2)], 1.0)
        self.assertEqual(beta[(4, 0)], 1.0)
        self.assertAlmostEqual(beta[(3, 2)], 0.2)

    def test_special_elements(self):
        alpha, beta = bo.atom_configuration(24)                 # Cr 3d5 4s1
        self.assertEqual((alpha[(4, 0)], alpha[(3, 2)]), (1.0, 1.0))
        self.assertNotIn((3, 2), beta)
        alpha, beta = bo.atom_configuration(29)                 # Cu 3d10 4s1
        self.assertEqual((alpha[(4, 0)], beta[(4, 0)], beta[(3, 2)]), (1.0, 0.0, 1.0))
        self.assertAlmostEqual(bo.atom_configuration(78)[1][(5, 2)], 0.8)
        def electrons(z):
            alpha, beta = bo.atom_configuration(z)
            return sum((2 * l + 1) * o for conf in (alpha, beta) for (n, l), o in conf.items())

        for z in (24, 29, 41, 42, 44, 47, 78, 79):
            self.assertAlmostEqual(electrons(z), z, places=9, msg=z)
        # Rh as nbotools configures it: [Kr]/2 + 4d5 5s1 alpha (24, although
        # nbotools' alpha_electrons says 23) and [Kr]/2 + 4d 0.8 each beta (22).
        self.assertAlmostEqual(electrons(45), 46, places=9)
        with self.assertRaises(ValueError):
            bo.atom_configuration(89)

    def test_ecp_cores(self):
        self.assertEqual(bo.core_subshells(0), {})
        self.assertEqual(bo.core_subshells(10), {0: 2, 1: 1})               # 1s 2s 2p
        self.assertEqual(bo.core_subshells(28), {0: 3, 1: 2, 2: 1})         # ... 3s 3p 3d
        self.assertEqual(bo.core_subshells(46), {0: 4, 1: 3, 2: 2})         # ... 4s 4p 4d
        self.assertEqual(bo.core_subshells(60), {0: 4, 1: 3, 2: 2, 3: 1})   # ... 4f
        with self.assertRaises(ValueError):
            bo.core_subshells(5)


class SourceMatrixTests(unittest.TestCase):
    """Bond indices use the overlap and density the file provides."""

    def test_natural_orbital_molden_is_recognized(self):
        # Correlated methods write natural orbitals with Ene = Occup.
        occ = [1.9999, 1.98, 0.02, 0.0]
        self.assertTrue(bo.is_natural_orbital_molden(occ, occ))
        self.assertTrue(bo.is_natural_orbital_molden(occ, occ, occ[:3], occ[:3]))
        self.assertFalse(bo.is_natural_orbital_molden([-20.1, -1.2, 0.3, 0.9], [2, 2, 0, 0]))
        self.assertFalse(bo.is_natural_orbital_molden([2.0, 0.0], [2.0, 0.0], [-0.5], [1.0]))
        self.assertFalse(bo.is_natural_orbital_molden([], []))

    def test_hartree_fock_sources_have_a_fock_matrix(self):
        for kind, path in FECO5_SOURCES.items():
            if os.path.exists(path):
                with self.subTest(source=kind):
                    s = bo.source_matrices(path)[2]
                    self.assertIsNotNone(bo.ao_fock(path, s))

    def test_nbo_uses_the_47_matrices(self):
        path = FECO5_SOURCES["nbo"]
        if not os.path.exists(path):
            self.skipTest("no MOLDEN.47")
        import nbo_read
        p_alpha, p_beta, overlap, basis, _ = bo.source_matrices(path)
        _, mats = nbo_read.process_47_file(path, len(basis))
        self.assertIs(p_beta, p_alpha)                                  # closed shell
        np.testing.assert_array_equal(overlap, mats["OVERLAP"])
        np.testing.assert_allclose(2 * p_alpha, mats["DENSITY"], atol=0)
        self.assertAlmostEqual(np.trace(2 * p_alpha @ overlap), 96.0, places=4)

    def test_nbo_open_shell(self):
        if not os.path.exists(WATER_TRIPLET_47):
            self.skipTest("no triplet water")
        import nbo_read
        p_alpha, p_beta, overlap, basis, _ = bo.source_matrices(WATER_TRIPLET_47)
        _, mats = nbo_read.process_47_file(WATER_TRIPLET_47, len(basis))
        np.testing.assert_array_equal(p_alpha, mats["DENSITY_ALPHA"])
        np.testing.assert_array_equal(p_beta, mats["DENSITY_BETA"])

    def test_fchk_density_agrees_with_its_orbitals(self):
        path = FECO5_SOURCES["fchk"]
        if not os.path.exists(path):
            self.skipTest("no feco5-hf.fchk")
        p_alpha, p_beta, overlap, _, _ = bo.source_matrices(path)
        mo_alpha, _, mo_overlap, _, _ = bo.density_matrices(path)
        self.assertIs(p_beta, p_alpha)
        np.testing.assert_allclose(overlap, mo_overlap, atol=1e-12)
        np.testing.assert_allclose(p_alpha, mo_alpha, atol=1e-6)


class FeCO5AOTests(unittest.TestCase):
    def test_ao_mayer_matches_molden2aim_for_every_format(self):
        ref = feco5_reference()
        for kind, path in FECO5_SOURCES.items():
            if not os.path.exists(path):
                continue
            with self.subTest(source=kind):
                result = bo.compute_bond_orders(path)
                self.assertEqual(list(result["matrices"]), ["mayer", "wiberg", "nm"])
                self.assertEqual(result["basis"], "AO")
                np.testing.assert_allclose(result["matrices"]["mayer"], ref, atol=6e-5)

    def test_every_method_agrees_across_formats(self):
        # Wiberg and NM use the Loewdin-orthogonalized AO basis, the same for
        # every file holding this wavefunction.
        results = {kind: bo.compute_bond_orders(path) for kind, path in FECO5_SOURCES.items()
                   if os.path.exists(path)}
        if len(results) < 2:
            self.skipTest("fewer than two Fe(CO)5 sources")
        first = next(iter(results.values()))
        for kind, result in results.items():
            for method in ("wiberg", "nm"):
                with self.subTest(source=kind, method=method):
                    np.testing.assert_allclose(result["matrices"][method],
                                               first["matrices"][method], atol=1e-4)
        w = first["matrices"]["wiberg"]
        self.assertTrue(np.all(w[~np.eye(len(w), dtype=bool)] > -1e-12))   # sums of squares
        self.assertTrue(any("Löwdin-orthogonalized AO" in n for n in first["notes"]))

    def test_lowdin_basis_is_orthonormal(self):
        rng = np.random.default_rng(3)
        s, _, _ = random_system(rng, [3, 2], 2, 2)
        u = bo.lowdin_basis(None, s)
        np.testing.assert_allclose(u.T @ s @ u, np.eye(5), atol=1e-12)
        t = rng.normal(size=(5, 5))
        u = bo.lowdin_basis(t, s)
        np.testing.assert_allclose(u.T @ s @ u, np.eye(5), atol=1e-10)


@unittest.skipUnless(all(os.path.exists(CFOUR + ext) for ext in (".47", ".40", ".33")),
                     "Fe(CO)5 NBO fixtures not present")
class FeCO5NBOBasisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nao = bo.compute_bond_orders(CFOUR + ".47", basis_path=CFOUR + ".33")

    def test_nao_offers_every_method(self):
        self.assertEqual(list(self.nao["matrices"]), ["mayer", "wiberg", "nm"])
        self.assertEqual(self.nao["basis"], "NAOs (MOLDEN.33)")
        self.assertEqual(self.nao["notes"], [])
        # In an orthonormal basis Mayer and Wiberg indices are the same.
        np.testing.assert_allclose(self.nao["matrices"]["mayer"],
                                   self.nao["matrices"]["wiberg"], atol=1e-10)

    def test_nao_wiberg_matches_nbo7(self):
        w = self.nao["matrices"]["wiberg"]
        for row, values in NBO7_WIBERG_ROWS.items():
            off = [v for j, v in enumerate(w[row]) if j != row]
            ref = [v for j, v in enumerate(values) if j != row]
            np.testing.assert_allclose(off, ref, atol=6e-5)
        self.assertAlmostEqual(w[0, 0], NBO7_WIBERG_FE_TOTAL, places=4)

    def test_nao_nm_matches_nbotools(self):
        nm = self.nao["matrices"]["nm"]
        for (i, j), v in NBOTOOLS_NM.items():
            self.assertAlmostEqual(nm[i, j], v, delta=6e-5, msg=(i, j))

    def test_other_atom_centred_bases(self):
        if os.path.exists(CFOUR + ".35"):
            # NHOs mix NAOs within an atom only: the same Wiberg indices, and an
            # NM promolecule projected from the NAOs.
            nho = bo.compute_bond_orders(CFOUR + ".47", basis_path=CFOUR + ".35")
            self.assertEqual(list(nho["matrices"]), ["mayer", "wiberg", "nm"])
            np.testing.assert_allclose(nho["matrices"]["wiberg"],
                                       self.nao["matrices"]["wiberg"], atol=1e-8)
            self.assertTrue(any("NAO basis" in n for n in nho["notes"]))
            self.assertAlmostEqual(nho["matrices"]["nm"][1, 2],
                                   self.nao["matrices"]["nm"][1, 2], delta=0.1)
        if os.path.exists(CFOUR + ".32"):
            # PNAOs mix functions within an atom only, so Mayer is the AO Mayer.
            pnao = bo.compute_bond_orders(CFOUR + ".47", basis_path=CFOUR + ".32")
            self.assertEqual(list(pnao["matrices"]), ["mayer", "wiberg", "nm"])
            np.testing.assert_allclose(pnao["matrices"]["mayer"], feco5_reference(), atol=6e-5)
            self.assertTrue(any("Löwdin-orthogonalized PNAOs" in n for n in pnao["notes"]))

    def test_bond_orbital_basis_is_rejected(self):
        if not os.path.exists(CFOUR + ".37"):
            self.skipTest("no .37")
        with self.assertRaises(ValueError) as cm:
            bo.compute_bond_orders(CFOUR + ".47", basis_path=CFOUR + ".37")
        self.assertIn("not centred on single atoms", str(cm.exception))

    def test_nao_shells_match_nbo_labels(self):
        if not os.path.exists(CFOUR + ".46"):
            self.skipTest("no .46")
        import nbo_read
        pa, pb, s, basis, atom_info = bo.density_matrices(CFOUR + ".47")
        t = bo.key_basis(CFOUR + ".33", "alpha", s.shape[0])
        atoms_of = bo.assign_atoms(t, s, bo.ao_atoms(basis, len(atom_info)), len(atom_info))
        d = t.T @ s @ (pa + pb) @ s @ t
        energies = np.diag(t.T @ bo.ao_fock(CFOUR + ".47", s) @ t)
        z = [int(a[0]) for a in atom_info]
        shells = bo.nao_shells(t, s, basis, atoms_of, energies,
                               core=bo.core_electrons(CFOUR + ".47", len(z)))
        text = open(CFOUR + ".46").read().split("NAO")[1].split("NHO")[0]
        ref = [(int(atom), (int(n), "spdfghi".index(l)))
               for _sym, atom, n, l in re.findall(r"([A-Za-z]+)\s*(\d+)\(\s*(\d+)([a-z])", text)]
        got = [(int(a) + 1, sh) for a, sh in zip(atoms_of, shells)]
        # The promolecule only uses core and valence shells; NBO's numbering
        # of Rydberg NAOs among themselves need not match.
        occupied = {a: set(bo.atom_configuration(zz)[0]) | set(bo.atom_configuration(zz)[1])
                    for a, zz in enumerate(z, start=1)}
        core_valence = [k for k, (a, sh) in enumerate(ref) if sh in occupied[a]]
        self.assertGreater(len(core_valence), 50)
        self.assertEqual([got[k] for k in core_valence], [ref[k] for k in core_valence])
        self.assertEqual(sorted(got), sorted(ref))                  # same set of labels
        self.assertGreaterEqual(sum(g == r for g, r in zip(got, ref)), len(ref) - 12)


@unittest.skipUnless(os.path.exists(WATER_TRIPLET_47), "triplet water fixture not present")
class OpenShellTests(unittest.TestCase):
    def test_spin_densities_match_the_47_file(self):
        import nbo_read
        p_alpha, p_beta, overlap, basis, _ = bo.density_matrices(WATER_TRIPLET_47)
        _, mats = nbo_read.process_47_file(WATER_TRIPLET_47, len(basis))
        np.testing.assert_allclose(p_alpha, mats["DENSITY_ALPHA"], atol=1e-7)
        np.testing.assert_allclose(p_beta, mats["DENSITY_BETA"], atol=1e-7)
        self.assertAlmostEqual(np.trace((p_alpha + p_beta) @ overlap), 10.0, places=5)

    def test_symmetric_oh_bonds(self):
        m = bo.compute_bond_orders(WATER_TRIPLET_47)["matrices"]["mayer"]
        self.assertAlmostEqual(m[0, 1], m[0, 2], places=6)


if __name__ == "__main__":
    unittest.main()
