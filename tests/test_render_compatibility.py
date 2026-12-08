"""Render-window prerequisites and a standard-VTK fallback for blank viewports."""
import json
from unittest import mock

import numpy as np
import pytest
import viewer_harness as h

pytestmark = pytest.mark.skipif(h.SKIP_REASON is not None, reason=h.SKIP_REASON or "")


def test_normal_window_has_depth_peeling_compatible_buffers():
    v = h.make_viewer([h.make_cube(n=24)])
    try:
        assert v.plotter.ren_win.GetMultiSamples() == 0
        assert v.plotter.ren_win.GetAlphaBitPlanes() == 1
        image = h.render(v)  # the StartEvent observer selects passes for this frame
        assert v.plotter.renderer.GetUseFXAA()
        assert v.plotter.renderer.GetUseDepthPeeling()
        assert np.count_nonzero(np.min(image, axis=2) < 240) > 1000
    finally:
        v.plotter.close(); v.cube_store.close()


def test_safe_mode_survives_style_and_session_changes_and_exports():
    from exports import offscreen
    v = h.make_viewer([h.make_cube(n=24)])
    try:
        points = v.pos_mesh.points.copy()
        v.safe_render = True
        v._configure_renderer(); v._rebuild_mesh_overlay()
        v.set_lighting_preset("Glossy")
        v._apply_session_settings({"render_style": {"preset": "Default", "depth_peeling": True}})
        ren = v.plotter.renderer
        assert not ren.GetUseFXAA()
        assert not ren.GetUseDepthPeeling()
        assert not ren.GetUseOIT()
        assert v.pos_wire_actor.GetMapper().GetInput().GetNumberOfLines() > 0
        assert v.pos_wire_actor.GetShaderProperty().GetNumberOfShaderReplacements() == 0
        np.testing.assert_array_equal(v.pos_mesh.points, points)
        v.update_mesh_line_width(150)
        assert v.pos_wire_actor.GetProperty().GetLineWidth() == 1.5
        with mock.patch.object(offscreen, "configure_render_window", wraps=offscreen.configure_render_window) as configure:
            image = v._capture_frame(1, False)
        assert configure.call_args.args[1] is True
        assert np.count_nonzero(np.min(image, axis=2) < 240) > 1000
    finally:
        v.plotter.close(); v.cube_store.close()


def test_report_contains_live_context_and_selected_rendering_mode(tmp_path):
    from rendering.compatibility import write_render_report
    v = h.make_viewer([h.make_cube(n=20)])
    try:
        v.safe_render = True; v._configure_renderer(); v.plotter.render()
        path = tmp_path / "graphics.json"
        report = write_render_report(v.plotter, path)
        assert json.loads(path.read_text()) == report
        assert report["safe_render"] is True
        assert report["multisamples"] == 0
        assert report["alpha_bit_planes"] == 1
        assert not report["fxaa"] and not report["oit"]
        assert report["capabilities"]
        assert report["render_window"] == v.plotter.ren_win.GetClassName()
    finally:
        v.plotter.close(); v.cube_store.close()
