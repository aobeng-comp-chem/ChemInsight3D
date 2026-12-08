"""Graphics compatibility and diagnostics; no scalar or basis-data changes."""
import json
import platform
from pathlib import Path


def configure_render_window(plotter, safe_render=False):
    """Set VTK transparency prerequisites before the first real frame.

    VTK depth peeling requires alpha planes and no multisample framebuffer.
    Safe mode also avoids the OIT pipeline; its transparency is approximate.
    """
    plotter._ci3d_safe_render = bool(safe_render)
    plotter.ren_win.SetMultiSamples(0)
    plotter.ren_win.SetAlphaBitPlanes(1)
    plotter.renderer.SetUseOIT(not safe_render)


def write_render_report(plotter, path):
    """Write details of the actual application's render window for diagnosis."""
    import pyvista as pv
    import vtk
    from PyQt5.QtCore import QT_VERSION_STR

    window, renderer = plotter.ren_win, plotter.renderer
    report = {
        "platform": platform.platform(), "python": platform.python_version(),
        "vtk": vtk.vtkVersion.GetVTKVersion(), "pyvista": pv.__version__,
        "qt": QT_VERSION_STR, "render_window": window.GetClassName(),
        "safe_render": bool(getattr(plotter, "_ci3d_safe_render", False)),
        "window_size": list(window.GetSize()), "multisamples": window.GetMultiSamples(),
        "alpha_bit_planes": window.GetAlphaBitPlanes(),
        "fxaa": bool(renderer.GetUseFXAA()), "oit": bool(renderer.GetUseOIT()),
        "depth_peeling_requested": bool(renderer.GetUseDepthPeeling()),
        "depth_peeling_used_last_frame": bool(renderer.GetLastRenderingUsedDepthPeeling()),
        "capabilities": window.ReportCapabilities(),
    }
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
