"""
NCI grids (nci.py) on analytic densities: the reduced density gradient of a
Gaussian matches its closed form, and the contact point between two
Gaussian "atoms" is a saddle with sign(lambda_2) < 0.
"""
import math
import unittest

import numpy as np

from analysis import nci as nci


def gaussian_density(centres, alpha=0.5, n=81, half=6.0, height=0.04):
    ax = np.linspace(-half, half, n)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    rho = np.zeros_like(x)
    for cx, cy, cz in centres:
        rho += height * np.exp(-alpha * ((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2))
    h = ax[1] - ax[0]
    return rho, (h, h, h), (x, y, z)


class NciTests(unittest.TestCase):
    def test_single_gaussian_matches_the_closed_form(self):
        alpha, a = 0.5, 0.04
        rho, spacing, (x, y, z) = gaussian_density([(0, 0, 0)], alpha=alpha, n=121, height=a)
        s, _ = nci.reduced_density_gradient(rho, spacing)
        r = np.sqrt(x * x + y * y + z * z)
        exact = 2 * alpha * r * rho / (nci._CF * rho ** (4 / 3))
        shell = (r > 1.0) & (r < 3.0)
        # Central differences at h = 0.1 bohr: about 1% error, shrinking as h^2.
        np.testing.assert_allclose(s[shell], exact[shell], rtol=1.5e-2)

    def test_dense_points_are_blanked(self):
        rho, spacing, _ = gaussian_density([(0, 0, 0)], height=0.2)
        s, _ = nci.reduced_density_gradient(rho, spacing)
        self.assertTrue(np.all(s[rho > nci.RHO_CUTOFF] == nci.S_BLANK))
        self.assertTrue(np.all(s <= nci.S_BLANK))

    def test_contact_between_two_atoms_is_attractive_saddle(self):
        rho, spacing, (x, y, z) = gaussian_density([(-2, 0, 0), (2, 0, 0)])
        s, signed = nci.nci_grids(rho, spacing)
        mid = tuple(np.argmin(np.abs(a[:, 0, 0] if k == 0 else a[0, :, 0] if k == 1 else a[0, 0, :]))
                    for k, a in enumerate((x, y, z)))
        self.assertLess(signed[mid], 0)                       # lambda_2 < 0 at a bond-like saddle
        self.assertAlmostEqual(abs(signed[mid]), rho[mid])
        self.assertLess(s[mid], 0.05)                          # grad rho = 0 there

    def test_spacing_conversion(self):
        np.testing.assert_allclose(nci.spacing_in_bohr((0.529177,) * 3, False), (1.0,) * 3)
        self.assertEqual(nci.spacing_in_bohr((0.2,) * 3, True), (0.2, 0.2, 0.2))


if __name__ == "__main__":
    unittest.main()
