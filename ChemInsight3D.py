import pyvista as pv
import os
from rendering import appearance as appearance
import cube_store
from rendering import style as rendering_style
from exports import offscreen as offscreen_export
import ui_theme
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QMessageBox
from PyQt5.QtCore import QEvent, QObject, QTimer
import sys
from pyvistaqt import QtInteractor
from viewer.scene import SceneMixin
from viewer.camera import CameraMixin
from viewer.appearance import AppearanceMixin
from viewer.lighting import LightingMixin
from viewer.measure import MeasureMixin
from viewer.analysis import AnalysisMixin
from viewer.source_analysis import SourceAnalysisMixin
from viewer.export import ExportMixin
from viewer.files import FilesMixin
from viewer.sessions import SessionMixin
from viewer.panels import PanelsMixin
# Code moved out of this file into the modules below. Names this file does
# not use itself are still imported here, so ChemInsight3D.<name> keeps
# working for the tests and for scripts.
from elements import ELEMENT_DATA
from ui_common import _DialogCenterFilter
from source_details import (
    _PopulationAnalysisThread, _atom_symbol_map,
    _compute_population_analysis_from_details, _population_analysis_data,
    _population_report_text, _recognize_source_type, _source_type_label,
    _transform_to_key_basis
)
from dialogs.orbitals import (
    ESP_SURFACE_ISOVALUE, _FchkOrbitalPickerDialog, _KeyFilePickerDialog,
    _LocalizeOptionsDialog, _LocalizeThread, _LocalizedCubesThread,
    _LocalizedOrbitalPickerDialog, _MoldenOrbitalPickerDialog, _SpinDensityComputeThread,
    _open_energy_diagram
)
from dialogs.analysis import ContourViewerDialog, RadialDensityDialog, SourceDetailsDialog
from viewer.common import (
    APPEARANCE_DEBOUNCE_MS, ATOM_SPHERE_RESOLUTION, BOND_TUBE_SIDES,
    GRID_LINES_PER_AXIS, LABEL_MARGIN_PX, LOBE_NEG_COLOR, LOBE_POS_COLOR,
    MESH_LINE_COLOR, MESH_LINE_OPACITY, MESH_LINE_WIDTH, _hex_to_rgb255,
    _join_meshes, _sphere_mesh, _tube_mesh, _unit_sphere, _unit_tube,
    build_cartesian_grid_lines, is_open_surface, pad_grid_with_zeros,
    space_filling_radius
)


class _CloseGuard(QObject):
    """Event filter that asks before the main window closes (unsaved computed cubes)."""

    def __init__(self, confirm, parent=None):
        super().__init__(parent)
        self._confirm = confirm

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Close and not self._confirm():
            event.ignore()
            return True
        return False


class MultiCubeVisualizer(SceneMixin, CameraMixin, AppearanceMixin,
                          LightingMixin, MeasureMixin, AnalysisMixin,
                          SourceAnalysisMixin, ExportMixin, FilesMixin,
                          SessionMixin, PanelsMixin):
    """
    The ChemInsight3D window: a 3D view of a list of cubes with panels
    around it. Its parts live in the viewer/ package modules, one mixin each:

        viewer/scene.py              SceneMixin
        viewer/camera.py             CameraMixin
        viewer/appearance.py         AppearanceMixin
        viewer/lighting.py           LightingMixin
        viewer/measure.py            MeasureMixin
        viewer/analysis.py           AnalysisMixin
        viewer/source_analysis.py    SourceAnalysisMixin
        viewer/export.py             ExportMixin
        viewer/files.py              FilesMixin
        viewer/sessions.py           SessionMixin
        viewer/panels.py             PanelsMixin

    This class holds the state they share (__init__) and builds the window
    (visualize).
    """

    # (symbol, vdw_radius_Å, cov_radius_Å, bs_display_radius_Å, cpk_color); see elements.py
    ELEMENT_DATA = ELEMENT_DATA

    MAX_SELECTION = 4

    # -------------------------------------------------------------------------
    # Molecule themes
    #
    # Ball and Stick:
    #   Atoms  → compressed cov^0.6 scaling (VMD-style, reduces H/C size gap)
    #   Bonds  → 0.10 Å cylinders
    #
    # Sticks:
    #   No atom spheres at all.  Instead each bond cylinder is extended by
    #   half-a-radius on each end so it reaches cleanly into the atom centre.
    #   Result: a pure stick representation with no visible end-cap artefacts.
    #
    # Tubes (the Mathematica notebook's "Tubes" theme, also called licorice):
    #   Bonds only, one radius, ending in spheres of that same radius, so
    #   every tube end and joint is rounded. Each bond is split in colour at
    #   its midpoint, as Mathematica does.
    #
    # Space Filling:
    #   Atoms  → full VDW radius (CPK model), no bonds
    # -------------------------------------------------------------------------
    MOLECULE_THEMES = {
        "Ball and Stick": dict(
            mode='ball_and_stick',
            bond_radius_A=0.10,
        ),
        "Sticks": dict(
            mode='sticks',
            bond_radius_A=0.10,
        ),
        # 0.17 A matched the notebook's tube thickness in side-by-side renders.
        "Tubes": dict(
            mode='tubes',
            bond_radius_A=0.17,
        ),
        "Space Filling": dict(
            mode='space_filling',
            bond_radius_A=0.00,
        ),
    }

    def __init__(self, cube_files=None):
        self.cube_store = cube_store.CubeStore()   # grids on disk + small RAM cache
        self.cube_files = [os.path.abspath(f) for f in cube_files] if cube_files else []
        self.current_cube_index = 0
        self.cubes = []
        for fname in self.cube_files:
            self.cubes.append(self._make_record(self.read_cube(fname), source_path=fname,
                                                label=os.path.basename(fname)))
        # (no ValueError if empty — user can drag files in later)

        self.safe_render = False
        self.render_report_path = None
        self.current_isovalue  = 0.03
        self.current_mol_theme = "Ball and Stick"
        self.surface_opacity   = 1.0
        self.show_wireframe    = True    # the mesh overlay on the lobes
        self.mesh_line_width   = MESH_LINE_WIDTH   # mesh overlay line width (pixels)
        self.close_open_lobes  = False   # pad the grid so lobes cut by the box close
        self.open_lobes        = False   # last contour left a lobe cut open
        self.show_atom_labels  = False
        self.show_population_info = False
        self.background_color  = 'white'

        self.lobe_palette    = appearance.DEFAULT_PALETTE
        self.lobe_pos_color  = LOBE_POS_COLOR
        self.lobe_neg_color  = LOBE_NEG_COLOR
        self._base_lobe_pos_color = LOBE_POS_COLOR
        self._base_lobe_neg_color = LOBE_NEG_COLOR
        self._appearance_widgets = {}          # filled by _build_appearance_content
        self._appearance_timer = None
        self._pending_appearance_parts = set()
        self._label_atom_indices = []
        self._label_offset_key = None
        self._label_observer = None

        self.pos_actor       = None
        self.neg_actor       = None
        self.pos_wire_actor  = None
        self.neg_wire_actor  = None
        self.pos_mesh        = None
        self.neg_mesh        = None
        self.atom_actors     = []
        self.bond_actors     = []
        self.title_actor     = None
        self.population_actor = None
        self.atom_label_actors        = []
        self.selected_atoms           = []
        self.selected_atom_highlights = []

        self.plotter                    = None
        self._camera_framed             = False  # set once the first molecule has been framed
        self.app                        = None
        self.main_window                = None
        self._isovalue_timer            = None
        self._pending_isovalue          = None
        self._isovalue_debounce_ms      = 125
        self.isovalue_slider            = None
        self.isovalue_edit              = None


        # Cubes may pin their own isovalue (cube['isovalue'], e.g. an NCI
        # reduced-gradient cube at 0.5); leaving such a cube restores this one.
        self._on_pinned_cube            = False
        self._unpinned_isovalue         = self.current_isovalue
        self.surface_map_btn            = None
        self.opacity_slider             = None
        self.opacity_label_value        = None
        self.atom_scale                 = 1.0
        self.atom_scale_slider          = None
        self.atom_scale_label           = None
        self.bond_scale                 = 1.0
        self.bond_scale_slider          = None
        self.bond_scale_label           = None
        self.selected_atoms_list_widget = None
        self.selection_label            = None
        self.measurement_label          = None
        self.format_combo               = None
        self.resolution_combo           = None
        self.transp_bg_check            = None
        self.cube_list                  = None

        # Metadata panel
        self.metadata_label             = None
        self.iso_weight_combo           = None
        self.source_details_btn         = None
        self.bond_orders_btn            = None
        self.source_details             = None

        # Bond orders: results per source file, the window, and the 3D labels
        self._bond_order_results        = {}     # (source path, basis) -> compute_bond_orders result
        self._bond_order_errors         = {}     # (source path, basis) -> why it failed
        self._bond_order_pending        = None   # the latest (path, basis) asked for
        self._bond_order_thread         = None
        self._bond_order_dialog         = None
        self._bond_order_overlay        = None   # {'path', 'matrix', 'pairs'} while labels are on
        self.bond_order_actors          = []
        self._bond_label_pairs          = []     # (i, j) atoms of each bond-order label
        self._population_thread         = None
        self._population_target         = None   # details dict the running analysis is for
        self._population_choice         = None   # (label, value) of the last basis picked
        self._population_progress       = None

        # Session state
        self.session_file               = None
        self.recent_files               = []

        # Open panel references (non-modal dialogs)
        self._panels                    = {}

        # Lights, materials and depth peeling (see rendering_style)
        self.render_style               = rendering_style.RenderStyle()
        self._style_base_preset         = rendering_style.DEFAULT_PRESET
        self._lighting_timer            = None
        self._light_preset_buttons      = {}     # preset name -> radio button
        self._light_widgets             = {}     # control name -> (slider, spin box)
        self.rim_check = self.lock_check = None

        # Viewport measurement annotation actors
        self.measurement_actors         = []

        # UI theme (ui_theme.DARK or ui_theme.LIGHT); the manager is made with the app
        self.ui_theme                   = ui_theme.DARK
        self._theme_manager             = None

        # Animation
        self.anim_timer                 = None
        self.anim_playing               = False
        self.anim_spf                   = 1.0   # seconds per frame (default 1 s)
        self.play_btn                   = None
        self.spf_slider                 = None
        self.spf_label                  = None

    def visualize(self, startup_source=None):
        self.app = QApplication(sys.argv)
        self.app.setApplicationName("ChemInsight3D")
        self._dialog_center_filter = _DialogCenterFilter(self.app)
        self.app.installEventFilter(self._dialog_center_filter)
        self._theme_manager = ui_theme.ThemeManager(self.app)
        self.main_window = QMainWindow()
        self.main_window.setWindowTitle("ChemInsight3D")
        self.main_window.resize(1400, 900)

        central = QWidget(); cl = QVBoxLayout(central); cl.setContentsMargins(0,0,0,0)
        # lighting='none': the app owns every light (rendering_style); PyVista
        # would otherwise add its own light kit that the app cannot control.
        self.plotter = QtInteractor(central, lighting='none', multi_samples=0)
        cl.addWidget(self.plotter.interactor)
        self.main_window.setCentralWidget(central)

        # Orthographic (parallel) projection: with the default perspective
        # camera, mouse-wheel zoom dollies the camera physically closer to
        # the isosurface, and perspective foreshortening makes the near side
        # of a curved surface visibly bulge/warp the closer you get. Parallel
        # projection has no such foreshortening, so zoom (which now just
        # scales the parallel view) leaves the surface's true shape intact
        # at any zoom level.
        self.plotter.enable_parallel_projection()
        self._configure_renderer()

        self.create_toolbar_and_side_panel()

        # Atom picking is handled entirely by our own _on_left_click below
        # (it runs its own vtkCellPicker and highlight logic) -- we don't
        # use PyVista's enable_point_picking() at all. It still
        # registers its own competing 'LeftButtonPressEvent' observer and,
        # by default, clears "unpicked" actor representations and adds its
        # own marker mesh on every click -- which stomps on the selection
        # highlights _on_left_click just drew. So we skip it and just show
        # the same instructional text directly.
        self.plotter.add_text(
            "Left-click to select an atom.",
            font_size=18,
            name="_point_picking_message",
        )
        self.plotter.iren.interactor.AddObserver(
            "LeftButtonPressEvent", self._on_left_click
        )
        self.plotter.set_background(self.background_color)
        if self.cubes:
            self.update_visualization()
        self.plotter.show_axes()
        self._init_camera()
        self._quit_guard = _CloseGuard(self._confirm_quit, self.main_window)
        self.main_window.installEventFilter(self._quit_guard)
        self.app.aboutToQuit.connect(self._shutdown_store)
        self.main_window.show()
        if self.render_report_path:
            QTimer.singleShot(0, self._write_render_report)
        if startup_source is not None:
            # The orbital picker needs the window and Qt event loop to exist.
            QTimer.singleShot(0, lambda: self._load_startup_source(*startup_source))
        sys.exit(self.app.exec_())


# ── Entry point ───────────────────────────────────────────────────────────────

def _self_check():
    """
    Report whether each C++ extension loads and whether MP4 export has its
    ffmpeg. Returns 0 if every extension loads (and, in a bundle, ffmpeg is
    there too), else 1. From source, imageio-ffmpeg is optional.
    """
    import importlib
    import overlap_matrix

    # From source, overlap_matrix.py wraps the .so as _native. In a PyInstaller
    # bundle the .so sits beside it under the same name and is imported directly.
    native = getattr(overlap_matrix, "_native", overlap_matrix)
    results = {"overlap_matrix": getattr(native, "__file__", None)}
    for name in ("electron_density_opt_omp", "localization_native"):
        try:
            results[name] = importlib.import_module(name).__file__
        except ImportError:
            results[name] = None

    for name, path in results.items():
        print(f"{name:26s} {'OK   ' + path if path else 'MISSING (using Python fallback)'}")
    ok = all(results.values())

    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg = None
    print(f"{'ffmpeg (MP4 export)':26s} {'OK   ' + ffmpeg if ffmpeg else 'MISSING (GIF export only)'}")
    if getattr(sys, "frozen", False) and not ffmpeg:
        ok = False                       # a bundle must ship it
    return 0 if ok else 1


def _parse_startup_args(argv=None):
    """Validate startup paths before creating the viewer or reading a cube."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="ChemInsight3D", description="Visualize cubes or compute wavefunction grids")
    parser.add_argument(
        "files", nargs="*", metavar="FILE",
        help="Cube file(s), one .fchk/.fck/.molden source, or an NBO .47/.31 "
             "basis file followed optionally by its key file.")
    parser.add_argument("--self-check", action="store_true",
                        help="Report whether the C++ extensions load, then exit.")
    parser.add_argument("--safe-render", action="store_true",
                        help="Use standard grid lines and disable advanced GPU rendering passes.")
    parser.add_argument("--render-report", metavar="PATH",
                        help="Write graphics diagnostics from the live window to a JSON file.")
    args = parser.parse_args(argv)
    args.cube_files = []
    args.startup_source = None
    if args.self_check:
        return args

    paths = [os.path.abspath(path) for path in args.files]
    for path in paths:
        if not os.path.isfile(path):
            parser.error(f"File not found: {path}")
    kinds = [_recognize_source_type(path) for path in paths]
    if all(kind == "cube" for kind in kinds):
        args.cube_files = paths
    elif len(paths) == 1 and kinds[0] in {"fchk", "molden", "nbo"}:
        args.startup_source = (paths[0], kinds[0], None)
    elif (len(paths) == 2 and kinds[0] == "nbo"
          and (kinds[1] is None or os.path.splitext(paths[1])[1].lower() == ".31")):
        args.startup_source = (paths[0], "nbo", paths[1])
    else:
        parser.error("Use cube file(s), one .fchk/.fck/.molden source, or "
                     "an NBO .47/.31 basis file with an optional key file.")
    return args


def main(argv=None):
    args = _parse_startup_args(argv)
    if args.self_check:
        return _self_check()
    pv.global_theme.allow_empty_mesh = True
    viewer = MultiCubeVisualizer(args.cube_files)
    viewer.safe_render = args.safe_render
    viewer.render_report_path = args.render_report
    viewer.visualize(startup_source=args.startup_source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
