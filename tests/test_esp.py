"""
Electrostatic potential (esp.py and the C++ hermite_potential kernel).

Closed forms for single Gaussians; the far field of triplet water against its
dipole moment from the (separately tested) dipole integrals; and the
electronic potential against numerical integration of the density on a fine
grid. File-based tests are skipped when the fixtures are missing.
"""
import math
import os
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import erf

from analysis import esp as esp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WATER_TRIPLET_47 = os.path.join(ROOT, "test_files", "open", "water-b3lpy-def2tzvp-nbo.47")
FECO5_MOLDEN = os.path.join(ROOT, "test_files", "closed-shell", "cfour", "MOLDEN_new.molden")
BOHR = 0.529177249


def gaussian(orb_val, alpha, centre=(0.0, 0.0, 0.0), l=0):
    norm = (2 * alpha / math.pi) ** 0.75 * (2 * math.sqrt(alpha)) ** l
    return {"N": 1, "CENTER": 1, "LABEL": 1, "shell_num": 1, "type": orb_val,
            "orb_val": orb_val, "exps": [alpha], "coeffs": [norm],
            "xcenter": centre[0], "ycenter": centre[1], "zcenter": centre[2]}


class BoysTests(unittest.TestCase):
    def test_against_quadrature(self):
        for t in (0.0, 1e-6, 0.3, 4.0, 20.0, 40.0):
            f = esp.boys(6, np.array([t]))[:, 0]
            for n in range(7):
                exact = quad(lambda u: u ** (2 * n) * math.exp(-t * u * u), 0, 1)[0]
                self.assertAlmostEqual(f[n], exact, delta=1e-12 + 1e-10 * exact)


class GaussianTests(unittest.TestCase):
    def test_s_gaussian_potential_is_erf_over_r(self):
        a = 0.8
        d = esp.hermite_distributions([gaussian("s", a, (0.3, 0, 0))], np.array([[1.0]]))
        r = np.array([0.1, 0.5, 1.0, 2.0, 5.0, 12.0])
        pts = np.column_stack([0.3 + r, np.zeros_like(r), np.zeros_like(r)])
        for native in (False, True):
            v = esp.electronic_potential(d, pts, use_native=native)
            np.testing.assert_allclose(v, erf(np.sqrt(2 * a) * r) / r, rtol=1e-12)

    def test_s_p_overlap_density_has_a_dipole_far_field(self):
        # rho = 2 s pz: no charge, dipole along z of 2 <s|z|pz> = 1/sqrt(a).
        a = 0.6
        basis = [gaussian("s", a), dict(gaussian("pz", a, l=1), N=2)]
        d = esp.hermite_distributions(basis, np.array([[0.0, 1.0], [1.0, 0.0]]))
        pts = np.array([[0.0, 0.0, 25.0], [25.0, 0.0, 0.0]])
        v = esp.electronic_potential(d, pts)
        self.assertAlmostEqual(v[0], (1 / math.sqrt(a)) / 25.0 ** 2, delta=1e-9)
        self.assertAlmostEqual(v[1], 0.0, delta=1e-12)


@unittest.skipUnless(os.path.exists(FECO5_MOLDEN), "Fe(CO)5 fixture not present")
class NativeTests(unittest.TestCase):
    def test_native_matches_numpy(self):
        if esp._native() is None:
            self.skipTest("C++ extension without hermite_potential")
        from analysis import bond_orders as bo
        pa, pb, _s, basis, _ai = bo.density_matrices(FECO5_MOLDEN)
        d = esp.hermite_distributions(basis, pa + pb)
        pts = np.random.default_rng(0).uniform(-8, 8, size=(15, 3))
        np.testing.assert_allclose(esp.electronic_potential(d, pts, True),
                                   esp.electronic_potential_numpy(d, pts), rtol=1e-11)


@unittest.skipUnless(os.path.exists(WATER_TRIPLET_47), "triplet water fixture not present")
class WaterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from analysis import bond_orders as bo
        cls.pa, cls.pb, cls.s, cls.basis, cls.atom_info = bo.density_matrices(WATER_TRIPLET_47)
        cls.dists = esp.hermite_distributions(cls.basis, cls.pa + cls.pb)

    def test_far_field_is_the_dipole(self):
        import localization_methods as lm
        x = lm.dipole_matrices(self.basis)
        mu = -np.einsum("kmn,nm->k", x, self.pa + self.pb)
        mu += sum(z * np.array(xyz) / BOHR for z, *xyz in self.atom_info)
        for direction in np.eye(3):
            r1, r2 = 60.0, 120.0
            f = [esp.nuclear_potential(self.atom_info, [r * direction])[0]
                 - esp.electronic_potential(self.dists, np.array([r * direction]))[0]
                 for r in (r1, r2)]
            # V r^2 = mu.n + O(1/r): extrapolate the two radii to r -> infinity.
            g1, g2 = f[0] * r1 ** 2, f[1] * r2 ** 2
            self.assertAlmostEqual((r2 * g2 - r1 * g1) / (r2 - r1), mu @ direction, delta=2e-3)

    def test_electronic_potential_matches_grid_integration(self):
        from analysis import density as da
        ax = np.linspace(-8, 8, 201)
        h = ax[1] - ax[0]
        g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
        centres = np.array([a[1:] for a in self.atom_info]) / BOHR
        vals, vecs = np.linalg.eigh(self.s)
        s_half_inv = (vecs / np.sqrt(vals)) @ vecs.T
        # Occupied-like factors of P: P = F F^T with F = S^-1/2 (eigenvectors of S^1/2 P S^1/2).
        s_half = (vecs * np.sqrt(vals)) @ vecs.T
        w, u = np.linalg.eigh(s_half @ (self.pa + self.pb) @ s_half)
        keep = w > 1e-10
        f = s_half_inv @ u[:, keep] * np.sqrt(w[keep])
        rho_a, _ = da._occupied_densities_at_points(self.basis, centres, g, f, f[:, :0])
        point = np.array([0.37, 4.21, 3.13])                       # outside, between grid points
        numeric = np.sum(rho_a / np.linalg.norm(g - point, axis=1)) * h ** 3
        analytic = esp.electronic_potential(self.dists, point[None, :])[0]
        self.assertAlmostEqual(numeric, analytic, delta=3e-3 * analytic)

    def test_cube_has_the_viewer_format(self):
        r = esp.esp_cube_data(WATER_TRIPLET_47, grid_quality=30)
        self.assertEqual(r["grid"].shape, (r["nx"], r["ny"], r["nz"]))
        self.assertTrue(r["label"].endswith("_ESP"))
        self.assertGreater(r["grid"].max(), 1.0)                    # near the nuclei


@unittest.skipUnless(os.path.exists(FECO5_MOLDEN), "Fe(CO)5 fixture not present")
class ViewerTests(unittest.TestCase):
    def test_density_dialog_esp_option_colours_the_surface(self):
        from viewer_harness import SKIP_REASON, make_viewer
        if SKIP_REASON is not None:
            self.skipTest(SKIP_REASON)
        import ChemInsight3D as ci
        thread = ci._SpinDensityComputeThread(FECO5_MOLDEN, 40, 4.0, ["esp"])
        out = []
        thread.finished.connect(out.append)
        thread.error.connect(out.append)
        thread.run()
        self.assertIsInstance(out[0], dict, out)
        result = out[0]
        v = make_viewer([], size=(200, 160))
        self.addCleanup(v.plotter.close)
        v._load_computed_cubes(list(result["cubes"].values()) + [result["esp"]])
        dens = next(i for i, c in enumerate(v.cubes) if c['label'].endswith("TOTAL_DENSITY"))
        v.switch_cube(dens)
        self.assertAlmostEqual(v.current_isovalue, ci.ESP_SURFACE_ISOVALUE)
        self.assertIn("map", v.pos_mesh.point_data)
        vals = v.pos_mesh.point_data["map"]
        self.assertLess(vals.min(), 0)                            # O lone pairs negative
        self.assertGreater(vals.max(), 0)


if __name__ == "__main__":
    unittest.main()
