"""grid_utils.grid_mismatch: may two cubes be combined value by value?"""
import unittest

import numpy as np

from grid_utils import grid_mismatch

BOHR = 0.529177


def cube(origin=(-5.0, -5.0, -5.0), spacing=(0.2, 0.2, 0.2), dims=(10, 10, 10), unit_bohr=True):
    return dict(origin=np.array(origin), spacing=tuple(spacing), dimensions=dims, unit_bohr=unit_bohr)


class GridMismatchTests(unittest.TestCase):
    def test_same_grid_matches(self):
        self.assertIsNone(grid_mismatch(cube(), cube()))

    def test_different_dimensions(self):
        self.assertIn("dimensions", grid_mismatch(cube(), cube(dims=(10, 10, 11))))

    def test_shifted_origin(self):
        msg = grid_mismatch(cube(), cube(origin=(95.0, -5.0, -5.0)))
        self.assertIn("origins", msg)
        self.assertNotIn("spacings", msg)

    def test_different_spacing(self):
        self.assertIn("spacings", grid_mismatch(cube(), cube(spacing=(0.2, 0.25, 0.2))))

    def test_same_points_in_angstrom_match(self):
        ang = cube(origin=np.array([-5.0] * 3) * BOHR, spacing=[0.2 * BOHR] * 3, unit_bohr=False)
        self.assertIsNone(grid_mismatch(cube(), ang))

    def test_same_numbers_in_different_units_do_not_match(self):
        self.assertIsNotNone(grid_mismatch(cube(), cube(unit_bohr=False)))

    def test_six_decimal_rounding_is_tolerated(self):
        self.assertIsNone(grid_mismatch(cube(origin=(-5.0000004, -5.0, -5.0)), cube()))


if __name__ == "__main__":
    unittest.main()
