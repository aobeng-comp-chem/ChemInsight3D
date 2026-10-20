"""
Surfaces coloured by another cube, per-cube isovalues, and NCI analysis in
the viewer.
"""
import unittest

import numpy as np

from viewer_harness import BOHR, SKIP_REASON, make_cube, make_viewer

if SKIP_REASON is None:
    import ChemInsight3D as ci


def density_cube(n=48, half=7.0):
    """Two Gaussian 'atoms' 4 bohr apart: a density with a contact region between them."""
    ax = np.linspace(-half, half, n)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    rho = sum(0.04 * np.exp(-0.5 * ((x - cx) ** 2 + y ** 2 + z ** 2)) for cx in (-2.0, 2.0))
    result = dict(atom_info=[(1, -2.0 * BOHR, 0.0, 0.0), (1, 2.0 * BOHR, 0.0, 0.0)],
                  bohr_const=BOHR, origin=np.array([-half] * 3),
                  spacing=np.array([ax[1] - ax[0]] * 3), nx=n, ny=n, nz=n, grid=rho)
    return ci.MultiCubeVisualizer()._result_to_cube(result)


@unittest.skipIf(SKIP_REASON is not None, SKIP_REASON)
class SurfaceMapTests(unittest.TestCase):
    def setUp(self):
        self.v = make_viewer([density_cube(), make_cube()], size=(240, 200))
        self.addCleanup(self.v.plotter.close)

    def test_colouring_by_another_cube(self):
        v = self.v
        v.current_isovalue = 0.005
        v.set_surface_map(0, 1, cmap="RdBu", clim=(-0.5, 0.5), title="ESP")
        self.assertIn("map", v.pos_mesh.point_data)
        self.assertEqual(v.neg_mesh.n_points, 0)                     # one surface only
        self.assertEqual(v.pos_actor.GetMapper().GetArrayName() or "map", "map")
        self.assertIn("ESP", v.plotter.scalar_bars.keys())
        # The other cube is a p-like orbital along x: positive on +x.
        pts, vals = v.pos_mesh.points, v.pos_mesh.point_data["map"]
        self.assertGreater(vals[pts[:, 0] > 3].mean(), 0)
        self.assertLess(vals[pts[:, 0] < -3].mean(), 0)
        v.set_surface_map(0, None)
        self.assertNotIn("map", v.pos_mesh.point_data)
        self.assertEqual(len(v.plotter.scalar_bars), 0)

    def test_session_round_trip_by_position(self):
        v = self.v
        v.cubes[1]['isovalue'] = 0.2
        v.set_surface_map(0, 1, clim=None, title="t")
        saved = v._cube_settings_for_session()
        self.assertEqual(saved[0]['surface_map']['source_index'], 1)
        self.assertEqual(saved[1]['isovalue'], 0.2)
        self.assertIn('contour_colors', saved[1])
        for rec in v.cubes:
            rec.pop('surface_map', None); rec.pop('isovalue', None); rec.pop('contour_colors', None)
        v._restore_cube_settings(saved)
        self.assertEqual(v.cubes[0]['surface_map']['source'], v.cubes[1]['id'])
        self.assertEqual(v.cubes[1]['isovalue'], 0.2)
        self.assertEqual(v.cubes[1]['contour_colors']['positive_rgb'], v._base_lobe_pos_color)
        v._restore_cube_settings([{'surface_map': {'source_index': 9}}, "junk"])   # ignored

    def test_nci_adds_coloured_pinned_cubes(self):
        v = self.v
        v.current_isovalue = 0.03
        i_rdg, i_sgn = v.compute_nci_cubes(0)
        self.assertEqual(len(v.cubes), 4)
        self.assertTrue(v.cubes[i_rdg]['unsaved'])
        v.switch_cube(i_rdg)
        self.assertAlmostEqual(v.current_isovalue, 0.5)
        self.assertGreater(v.pos_mesh.n_points, 0)                    # the contact surface
        # Between two atoms the interaction is attractive-like: sign(l2) rho < 0.
        vals = v.pos_mesh.point_data["map"]
        near_mid = np.abs(v.pos_mesh.points[:, 0]) < 0.5
        self.assertLess(np.median(vals[near_mid]), 0)
        v.update_isovalue(0.4)
        self.assertAlmostEqual(v.cubes[i_rdg]['isovalue'], 0.4)      # the cube keeps its own
        v.switch_cube(1)
        self.assertAlmostEqual(v.current_isovalue, 0.03)             # restored on leaving


if __name__ == "__main__":
    unittest.main()
