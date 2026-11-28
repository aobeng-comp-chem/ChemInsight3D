"""
The share an isosurface encloses (isosurface_fraction.py), checked against a
hydrogen-like 1s orbital whose enclosed probability is known analytically,
and the metadata panel's "Encloses" line in the viewer.
"""
import math
import unittest

import numpy as np

from analysis import isosurface_fraction as isf
from viewer_harness import SKIP_REASON, make_cube, make_viewer


def hydrogen_1s(n=121, half=12.0):
    """psi = exp(-r) / sqrt(pi) on a cube grid (bohr)."""
    ax = np.linspace(-half, half, n)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    return np.exp(-r) / math.sqrt(math.pi)


def enclosed_1s_probability(radius):
    """Exact share of |psi_1s|^2 inside a sphere of this radius (bohr)."""
    return 1.0 - math.exp(-2 * radius) * (1 + 2 * radius + 2 * radius ** 2)


class EnclosedFractionTests(unittest.TestCase):
    def test_hydrogen_1s_matches_the_exact_probability(self):
        psi = hydrogen_1s()
        for radius in (1.0, 2.0, 3.0):
            c = math.exp(-radius) / math.sqrt(math.pi)          # psi(radius) = c
            self.assertAlmostEqual(isf.enclosed_fraction(psi, c, "orbital"),
                                   enclosed_1s_probability(radius), delta=0.01)

    def test_lower_isovalue_encloses_more(self):
        psi = hydrogen_1s(61)
        shares = [isf.enclosed_fraction(psi, c) for c in (0.3, 0.1, 0.01)]
        self.assertEqual(shares, sorted(shares))

    def test_both_signs_count(self):
        data = np.array([3.0, -3.0, 1.0, -1.0])
        self.assertEqual(isf.enclosed_fraction(data, 3.0, "orbital"), 0.9)    # 18 of 20
        self.assertEqual(isf.enclosed_fraction(data, 3.0, "density"), 0.75)  # 6 of 8

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            isf.enclosed_fraction(np.ones(4), 0.5, "charge")
        self.assertEqual(isf.enclosed_fraction(np.zeros(4), 0.1), 0.0)


class GuessWeightTests(unittest.TestCase):
    def test_guesses(self):
        self.assertEqual(isf.guess_weight(0.0, 2.0), "density")
        self.assertEqual(isf.guess_weight(-1e-9, 1.0), "density")                  # round-off
        self.assertEqual(isf.guess_weight(-0.5, 1.0), "orbital")
        self.assertEqual(isf.guess_weight(-0.5, 1.0, "mol_SPIN_DENSITY"), "density")


@unittest.skipIf(SKIP_REASON is not None, SKIP_REASON)
class MetadataReadoutTests(unittest.TestCase):
    def test_metadata_shows_the_enclosed_share(self):
        v = make_viewer([make_cube()])
        self.addCleanup(v.plotter.close)
        v.current_isovalue = 0.2
        share = 100 * isf.enclosed_fraction(v.cubes[0]['data'], 0.2, "orbital")
        self.assertIn(f"Encloses:   {share:.1f}% of ψ²", v._cube_metadata_text())

    def test_one_signed_orbital_is_measured_as_psi_squared_when_known(self):
        cube = dict(make_cube(n=61, half=12.0), data=hydrogen_1s(61, 12.0))
        v = make_viewer([dict(cube, iso_weight="orbital"), cube])
        self.addCleanup(v.plotter.close)
        radius = 2.0
        v.current_isovalue = math.exp(-radius) / math.sqrt(math.pi)
        share = 100 * isf.enclosed_fraction(v.cubes[0]['data'], v.current_isovalue, "orbital")
        self.assertAlmostEqual(share, 100 * enclosed_1s_probability(radius), delta=1.0)
        self.assertIn(f"Encloses:   {share:.1f}% of ψ²", v._cube_metadata_text())

        v.current_cube_index = 1                    # same grid, nothing says it is an orbital
        self.assertIn("of |ρ|", v._cube_metadata_text())
        v.set_iso_weight(1, "orbital")              # the panel's "Encloses as" choice
        self.assertIn(f"Encloses:   {share:.1f}% of ψ²", v._cube_metadata_text())


if __name__ == "__main__":
    unittest.main()
