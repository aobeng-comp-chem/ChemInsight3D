"""
Boys localization (localization_methods.py) and its dipole integrals.

Synthetic checks cover the Jacobi engine and the integral bookkeeping; the
Fe(CO)5 and triplet-water checks run Boys localization on real wavefunctions
and are skipped when those fixture files are missing.
"""
import math
import os
import unittest

import numpy as np

import localization_methods as lm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FECO5_MOLDEN = os.path.join(ROOT, "test_files", "closed-shell", "cfour", "MOLDEN_new.molden")
WATER_TRIPLET_47 = os.path.join(ROOT, "test_files", "open", "water-b3lpy-def2tzvp-nbo.47")
BOHR = 0.52917721


def s_function(centre, alpha=0.8, center_index=1):
    """One normalized s Gaussian in the readers' basis-function schema."""
    norm = (2 * alpha / math.pi) ** 0.75
    return {"N": 1, "CENTER": center_index, "LABEL": 1, "shell_num": 1, "type": "s",
            "orb_val": "s", "exps": [alpha], "coeffs": [norm],
            "xcenter": centre[0], "ycenter": centre[1], "zcenter": centre[2]}


def p_function(centre, comp, alpha=0.5):
    norm = (2 * alpha / math.pi) ** 0.75 * 2 * math.sqrt(alpha)
    return {**s_function(centre, alpha), "LABEL": 101, "type": comp, "orb_val": comp,
            "coeffs": [norm]}


def random_symmetric_set(rng, n_comp, n):
    a = rng.normal(size=(n_comp, n, n))
    return a + a.transpose(0, 2, 1)


def rotated_objective(q, gamma):
    c, s = math.cos(gamma), math.sin(gamma)
    r = np.array([[c, -s], [s, c]])
    return lm.objective(np.einsum("ij,ajk,kl->ail", r.T, q, r))


class JacobiTests(unittest.TestCase):
    def test_pair_angle_is_the_best_rotation(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            q = random_symmetric_set(rng, 4, 2)
            gamma = lm._pair_angle(q[:, 0, 0], q[:, 1, 1], q[:, 0, 1]) or 0.0
            scan = max(rotated_objective(q, g) for g in np.linspace(-math.pi, math.pi, 2001))
            self.assertGreaterEqual(rotated_objective(q, gamma), scan - 1e-6 * max(1.0, scan))

    def test_sweeps_increase_the_objective_and_keep_u_orthogonal(self):
        rng = np.random.default_rng(2)
        q = random_symmetric_set(rng, 5, 8)
        u, converged, _ = lm.jacobi_localize(q, seed=3)
        self.assertTrue(converged)
        np.testing.assert_allclose(u.T @ u, np.eye(8), atol=1e-12)
        rotated = np.einsum("ij,ajk,kl->ail", u.T, q, u)
        self.assertGreater(lm.objective(rotated), lm.objective(q))

    def test_unknown_method_is_rejected(self):
        with self.assertRaises(ValueError):
            lm.localize(np.eye(2), "edmiston", [])


class IntegralTests(unittest.TestCase):
    def test_s_function_position_is_its_centre(self):
        centre = (0.3, -1.2, 2.5)
        x = lm.dipole_matrices([s_function(centre)])
        np.testing.assert_allclose(x[:, 0, 0], centre, atol=1e-10)

    def test_s_p_dipole_matches_the_analytic_value(self):
        # <s|x|p_x> on one centre = 1 / (2 sqrt(alpha)) for equal exponents alpha.
        alpha = 0.7
        basis = [s_function((0, 0, 0), alpha), p_function((0, 0, 0), "px", alpha)]
        x = lm.dipole_matrices(basis)
        self.assertAlmostEqual(x[0, 0, 1], 1 / (2 * math.sqrt(alpha)), places=10)
        self.assertAlmostEqual(x[1, 0, 1], 0.0, places=12)


@unittest.skipUnless(os.path.exists(FECO5_MOLDEN), "Fe(CO)5 fixture not present")
class FeCO5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import localization_io as li
        import read_molden
        cls.cmo, cls.s, cls.basis = li.get_localization_inputs(FECO5_MOLDEN)
        _, _, cls.atom_info = read_molden.load_basis_from_molden(FECO5_MOLDEN)
        cls.n_occ = li.get_num_occupied_orbitals(FECO5_MOLDEN)
        cls.c_occ = cls.cmo[:, :cls.n_occ]

    def test_dipole_cancels_for_a_symmetric_molecule(self):
        x = lm.dipole_matrices(self.basis)
        electronic = -2 * np.einsum("kmn,mi,ni->k", x, self.c_occ, self.c_occ)
        nuclear = sum(np.array(a[1:]) / BOHR * a[0] for a in self.atom_info)
        np.testing.assert_allclose(electronic + nuclear, 0.0, atol=1e-4)

    def test_boys_localizes_the_same_space(self):
        c, info = lm.localize(self.c_occ, "boys", self.basis)
        self.assertTrue(info["converged"])
        np.testing.assert_allclose(c.T @ self.s @ c, np.eye(c.shape[1]), atol=1e-8)
        projector = self.c_occ @ self.c_occ.T @ self.s
        self.assertLess(np.abs(projector @ c - c).max(), 1e-8)   # same space
        q0 = lm.boys_matrices(self.c_occ, self.basis)
        self.assertGreater(info["objective"], lm.objective(q0))

    def test_localize_source_with_boys(self):
        import localization_io as li
        out = li.localize_source(FECO5_MOLDEN, space="occupied_valence", method="boys")
        self.assertEqual(out["method"], "boys")
        self.assertIn("_BOYS_occupied_valence", out["label_base"])
        c = out["localized_cmo"]
        np.testing.assert_allclose(c.T @ self.s @ c, np.eye(c.shape[1]), atol=1e-8)
        self.assertTrue(np.all(np.diff(out["energies"]) >= -1e-12))
        with self.assertRaises(ValueError):
            li.localize_source(FECO5_MOLDEN, method="edmiston")


@unittest.skipUnless(os.path.exists(WATER_TRIPLET_47), "triplet water fixture not present")
class OpenShellTests(unittest.TestCase):
    def test_boys_per_spin(self):
        import localization_io as li
        for spin, n in (("alpha", 6), ("beta", 4)):
            with self.subTest(spin=spin):
                out = li.localize_source(WATER_TRIPLET_47, spin=spin, method="boys")
                self.assertEqual(out["localized_cmo"].shape[1], n)
                np.testing.assert_allclose(out["occupations"], 1.0)


if __name__ == "__main__":
    unittest.main()
