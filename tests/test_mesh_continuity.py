"""Screen-space coverage of curves behind a translucent isosurface."""
import numpy as np
import pytest
import viewer_harness as h

pytestmark = pytest.mark.skipif(h.SKIP_REASON is not None, reason=h.SKIP_REASON or "")


def _curve_samples(lines):
    pieces = []
    for i in range(lines.n_cells):
        pts = lines.get_cell(i).points
        for start, end in zip(pts[:-1], pts[1:]):
            n = max(2, int(np.linalg.norm(end - start) * 1500))
            pieces.append(start + (end - start) * np.linspace(0, 1, n)[:, None])
    return np.vstack(pieces)


def _project(points, plotter):
    m = plotter.camera.GetCompositeProjectionTransformMatrix(plotter.renderer.GetTiledAspectRatio(), 0, 1)
    matrix = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
    clip = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    ndc = clip[:, :2] / clip[:, 3:4]
    return np.rint((ndc[:, 0] + 1) * 250).astype(int), np.rint((1 - ndc[:, 1]) * 250).astype(int)


def test_rear_curves_remain_visible_with_smoothing_and_depth_peeling():
    import pyvista as pv
    import ChemInsight3D as ci
    from rendering import style as rs
    if not rs.depth_peeling_supported():
        pytest.skip("this OpenGL driver cannot depth-peel, so the app does not use it")
    p = pv.Plotter(off_screen=True, window_size=(500, 500), lighting="none")
    try:
        sphere = pv.Sphere(theta_resolution=100, phi_resolution=100)
        original = sphere.points.copy()
        rear = ci.build_cartesian_grid_lines(sphere).clip(normal=(0, 0, 1), origin=(0, 0, -.15), invert=True)
        p.add_mesh(sphere, color=(.3, .6, .8), opacity=.55, lighting=False)
        from rendering.mesh import apply_cartesian_grid
        rear_surface = sphere.clip(normal=(0, 0, 1), origin=(0, 0, -.15), invert=True)
        actor = p.add_mesh(rear_surface, color=ci.MESH_LINE_COLOR, opacity=ci.MESH_LINE_OPACITY,
                           line_width=ci.MESH_LINE_WIDTH, lighting=False)
        apply_cartesian_grid(actor, sphere.bounds, ci.GRID_LINES_PER_AXIS, ci.MESH_LINE_WIDTH)
        actor.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(0, -4)
        rs.apply_render_style(p, rs.RenderStyle())
        p.set_background("white"); p.enable_parallel_projection()
        p.camera_position = [(0, 0, 5), (0, 0, 0), (0, 1, 0)]
        p.camera.parallel_scale = .6
        actor.SetVisibility(False); p.render()
        baseline = p.screenshot(return_img=True).astype(float)
        actor.SetVisibility(True); p.render()
        rendered = p.screenshot(return_img=True).astype(float)
        x, y = _project(_curve_samples(rear), p)
        darkening = np.max(baseline - rendered, axis=2)
        present = np.zeros(len(x), dtype=bool)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                present |= darkening[np.clip(y + dy, 0, 499), np.clip(x + dx, 0, 499)] > 2
        assert present.mean() > .995
        assert bool(p.renderer.GetUseFXAA()) == rs.fxaa_supported()
        assert p.renderer.GetLastRenderingUsedDepthPeeling()
        np.testing.assert_array_equal(sphere.points, original)
        # Far-side grid fragments must not leak as dashed marks through an
        # opaque front surface, even though the grid actor is translucent.
        surface_actor = next(a for a in p.actors.values() if a is not actor and hasattr(a, "GetProperty"))
        surface_actor.GetProperty().SetOpacity(1.0)
        actor.SetVisibility(False); p.render()
        opaque_baseline = p.screenshot(return_img=True).copy()
        actor.SetVisibility(True); p.render()
        np.testing.assert_array_equal(p.screenshot(return_img=True), opaque_baseline)
    finally:
        p.close()



def test_export_copies_grid_shader_and_scales_width_without_mutating_source():
    import vtk
    from rendering.mesh import apply_cartesian_grid, WIDTH_UNIFORM
    from exports.offscreen import _copy_actor
    import pyvista as pv
    p = pv.Plotter(off_screen=True)
    try:
        sphere = pv.Sphere()
        actor = p.add_mesh(sphere)
        apply_cartesian_grid(actor, sphere.bounds)
        actor.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(0, -4)
        copied = _copy_actor(actor, 3)
        width = vtk.reference(0.0)
        assert copied.GetShaderProperty().GetFragmentCustomUniforms().GetUniformf(WIDTH_UNIFORM, width)
        assert float(width) == 3
        assert actor.GetShaderProperty().GetFragmentCustomUniforms().GetUniformf(WIDTH_UNIFORM, width)
        assert float(width) == 1
        assert copied.GetShaderProperty().GetNumberOfShaderReplacements() == actor.GetShaderProperty().GetNumberOfShaderReplacements()
    finally:
        p.close()
