"""
Natural atomic orbitals built from the density (nao.py), and bond indices in
them, for sources without NBO output.

Validation (Fe(CO)5 in test_files/closed-shell/cfour, skipped when missing):
built from the .47 density, our pre-NAOs are NBO 7's PNAOs (MOLDEN.32) and
our NAOs its NAOs (MOLDEN.33), so the bond indices in them equal those in
NBO's NAO basis: NBO 7's NAO Wiberg indices and the author's nbotools
Nalewajski-Mrozek indices.
"""
import os
import unittest

import numpy as np

from analysis import bond_orders as bo
from analysis import nao as nao

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFOUR = os.path.join(ROOT, "test_files", "closed-shell", "cfour", "MOLDEN")
FECO5_SOURCES = {
    "nbo": CFOUR + ".47",
    "fchk": os.path.join(ROOT, "test_files", "closed-shell", "gaussian", "feco5-hf.fchk"),
    "molden": CFOUR + "_new.molden",
}
WATER_TRIPLET_47 = os.path.join(ROOT, "test_files", "open", "water-b3lpy-def2tzvp-nbo.47")

# NBO 7 NAO Wiberg indices (Fe-C2, C2-O3, Fe-C4, C4-O5) and nbotools NM indices.
NBO7_WIBERG = {(0, 1): 0.5868, (1, 2): 2.1083, (0, 3): 0.5272, (3, 4): 2.0646}
NBOTOOLS_NM = {(0, 1): 0.9817, (1, 2): 2.4584, (0, 3): 0.8912, (3, 4): 2.4751}


def build(path):
    pa, pb, s, basis, atom_info = bo.source_matrices(path)
    z = [int(round(float(a[0]))) for a in atom_info]
    t, atoms_of, occ = nao.natural_atomic_orbitals(
        pa + pb, s, basis, z, bo.core_electrons(path, len(z)))
    return pa, pb, s, basis, atom_info, t, atoms_of, occ


class MinimalBasisTests(unittest.TestCase):
    def test_minimal_counts(self):
        self.assertEqual(nao.minimal_counts(1), {0: 1})
        self.assertEqual(nao.minimal_counts(6), {0: 2, 1: 1})
        self.assertEqual(nao.minimal_counts(26), {0: 4, 1: 2, 2: 1})     # 1s-4s, 2p 3p, 3d
        self.assertEqual(nao.minimal_counts(44, 28), {0: 2, 1: 1, 2: 1})  # ECP28: 4s 5s, 4p, 4d

    def test_core_counts(self):
        self.assertEqual(nao.core_counts(1), {})
        self.assertEqual(nao.core_counts(6), {0: 1})                       # 1s
        self.assertEqual(nao.core_counts(26), {0: 3, 1: 2})                # [Ar]
        self.assertEqual(nao.core_counts(31), {0: 3, 1: 2, 2: 1})          # [Ar] 3d10
        self.assertEqual(nao.core_counts(44, 28).get(0), 1)                # ECP28: 4s, 4p left
        self.assertEqual(nao.core_counts(44, 28).get(1), 1)
        self.assertEqual(nao.core_counts(44, 28).get(2, 0), 0)

    def test_no_ecp_is_detected_for_all_electron_bases(self):
        for kind, path in FECO5_SOURCES.items():
            if os.path.exists(path):
                with self.subTest(source=kind):
                    pa, pb, s, basis, atom_info = bo.source_matrices(path)
                    z = [int(round(float(a[0]))) for a in atom_info]
                    self.assertEqual(nao.detect_core_electrons(pa + pb, s, basis, z), [0] * len(z))
                    self.assertEqual(bo.source_core_electrons(path, pa + pb, s, basis, atom_info),
                                     [0] * len(z))

    def test_ecp_is_detected_when_the_core_functions_are_missing(self):
        # One atom (Z = 37, ECP28 in def2) carrying only 5s and 4s/4p-like
        # functions, all doubly occupied: no room for the 1s-3d core, so the
        # smallest ECP whose remaining core (4s, 4p) is filled is ECP28.
        basis = [{"CENTER": 1, "orb_val": c} for c in ("s", "s", "px", "py", "pz")]
        p = np.diag([2.0, 1.0, 2.0, 2.0, 2.0])            # 4s2 5s1 4p6: Rb's 9 valence electrons
        self.assertEqual(nao.detect_core_electrons(p, np.eye(5), basis, [37]), [28])

    def test_molden_without_pseudo_section(self):
        path = FECO5_SOURCES["molden"]
        if not os.path.exists(path):
            self.skipTest("no Molden fixture")
        self.assertIsNone(bo._molden_core_electrons(path, 11))
        self.assertEqual(bo.core_electrons(path, 11), [0] * 11)

    def test_incomplete_component_sets_are_refused(self):
        basis = [{"CENTER": 1, "orb_val": c} for c in ("s", "px", "py")]
        with self.assertRaises(ValueError):
            nao.natural_atomic_orbitals(np.eye(3), np.eye(3), basis, [1])

    def test_one_atom_in_an_orthonormal_basis(self):
        # Orthonormal AOs of one atom: the NAOs diagonalize the density's
        # component-averaged blocks, and occupancies sum to the electrons.
        basis = [{"CENTER": 1, "orb_val": c} for c in ("s", "s", "px", "py", "pz")]
        p = np.diag([1.0, 0.2, 0.4, 0.4, 0.4])
        p[0, 1] = p[1, 0] = 0.3
        t, atoms_of, occ = nao.natural_atomic_orbitals(p, np.eye(5), basis, [5])
        np.testing.assert_allclose(t.T @ t, np.eye(5), atol=1e-12)
        self.assertAlmostEqual(occ.sum(), np.trace(p), places=12)
        np.testing.assert_allclose(sorted(occ[:2]), sorted(np.linalg.eigvalsh(p[:2, :2])), atol=1e-12)
        self.assertEqual(list(atoms_of), [0] * 5)


@unittest.skipUnless(all(os.path.exists(CFOUR + e) for e in (".47", ".32", ".33")),
                     "Fe(CO)5 NBO fixtures not present")
class FeCO5Tests(unittest.TestCase):
    """Our NAOs from the .47 density against the ones NBO 7 wrote for it."""

    @classmethod
    def setUpClass(cls):
        cls.pa, cls.pb, cls.s, cls.basis, cls.atom_info, cls.t, cls.atoms_of, cls.occ = \
            build(CFOUR + ".47")
        cls.gamma = cls.s @ (cls.pa + cls.pb) @ cls.s

    def twins(self, ours, key_file):
        """Best overlap of each of NBO's functions with ours, and which of ours it is."""
        ref = bo.key_basis(key_file, "alpha", len(self.s))
        ov = np.abs(ours.T @ self.s @ ref)
        return ref, ov.max(axis=0), ov.argmax(axis=0)

    def test_orthonormal_and_complete(self):
        np.testing.assert_allclose(self.t.T @ self.s @ self.t, np.eye(len(self.s)), atol=1e-8)
        electrons = np.trace((self.pa + self.pb) @ self.s)
        self.assertAlmostEqual(electrons, 96.0, places=4)        # as stored in the .47
        self.assertAlmostEqual(self.occ.sum(), electrons, places=8)

    def test_pre_naos_are_nbos_pnaos(self):
        nbas = len(self.s)
        meta = [(int(bf["CENTER"]) - 1, nao._l_of(bf["orb_val"]), bf["orb_val"])
                for bf in self.basis]
        pnao, _, _ = nao._rotate(np.eye(nbas), meta, self.gamma, self.s, range(nbas))
        _, best, twin = self.twins(pnao, CFOUR + ".32")
        self.assertEqual(len(set(twin)), nbas)                     # one to one
        self.assertGreater(best.min(), 0.99999)

    def test_naos_are_nbos_naos(self):
        ref, best, twin = self.twins(self.t, CFOUR + ".33")
        self.assertEqual(len(set(twin)), len(self.s))              # one to one
        self.assertGreater(best.min(), 0.9999)
        occ_nbo = np.diag(ref.T @ self.gamma @ ref)
        np.testing.assert_allclose(self.occ[twin], occ_nbo, atol=1e-7)
        self.assertGreater(best[occ_nbo > 1e-3].min(), 0.99999)

    def test_core_naos_are_core_pnaos(self):
        # NBO leaves the core functions as they are; so do we.
        ref, best, twin = self.twins(self.t, CFOUR + ".32")
        fe_core = [k for k in range(len(self.occ)) if self.atoms_of[k] == 0 and self.occ[k] > 1.999]
        self.assertEqual(len(fe_core), 3 + 2 * 3)                  # 1s 2s 3s, 2p 3p
        ov = np.abs(self.t[:, fe_core].T @ self.s @ ref).max(axis=1)
        self.assertGreater(ov.min(), 0.99999)

    def test_bond_indices_equal_those_in_nbos_naos(self):
        ours = bo.compute_bond_orders(CFOUR + ".47", basis_path=bo.COMPUTED_NAO)
        nbo = bo.compute_bond_orders(CFOUR + ".47", basis_path=CFOUR + ".33")
        self.assertEqual(ours["basis"], bo.COMPUTED_NAO_LABEL)
        self.assertEqual(list(ours["matrices"]), ["mayer", "wiberg", "nm"])
        for method in ("mayer", "wiberg", "nm"):
            np.testing.assert_allclose(ours["matrices"][method], nbo["matrices"][method],
                                       atol=1e-7, err_msg=method)
        for (i, j), v in NBO7_WIBERG.items():
            self.assertAlmostEqual(ours["matrices"]["wiberg"][i, j], v, delta=6e-5, msg=(i, j))
        for (i, j), v in NBOTOOLS_NM.items():
            self.assertAlmostEqual(ours["matrices"]["nm"][i, j], v, delta=6e-5, msg=(i, j))


class FormatTests(unittest.TestCase):
    def test_same_naos_indices_from_every_format(self):
        results = {kind: bo.compute_bond_orders(path, basis_path=bo.COMPUTED_NAO)
                   for kind, path in FECO5_SOURCES.items() if os.path.exists(path)}
        if len(results) < 2:
            self.skipTest("fewer than two Fe(CO)5 sources")
        first = next(iter(results.values()))
        for kind, r in results.items():
            for method in ("wiberg", "nm"):
                with self.subTest(source=kind, method=method):
                    np.testing.assert_allclose(r["matrices"][method],
                                               first["matrices"][method], atol=1e-4)

    @unittest.skipUnless(os.path.exists(WATER_TRIPLET_47), "triplet water fixture not present")
    def test_open_shell(self):
        pa, pb, s, _, _, t, _, occ = build(WATER_TRIPLET_47)
        self.assertIsNot(pb, pa)
        np.testing.assert_allclose(t.T @ s @ t, np.eye(len(s)), atol=1e-8)
        self.assertAlmostEqual(occ.sum(), 10.0, places=5)
        m = bo.compute_bond_orders(WATER_TRIPLET_47, basis_path=bo.COMPUTED_NAO)["matrices"]
        self.assertAlmostEqual(m["wiberg"][0, 1], m["wiberg"][0, 2], places=6)   # two O-H


if __name__ == "__main__":
    unittest.main()
