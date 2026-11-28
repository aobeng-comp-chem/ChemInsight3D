"""
The viewer's camera.

CameraMixin is one part of MultiCubeVisualizer (ChemInsight3D.py),
which inherits it; its methods use the viewer's state through self.
"""
import numpy as np
import math
from contextlib import contextmanager
from rendering import camera as camera_utils
from PyQt5.QtWidgets import QVBoxLayout, QPushButton, QLabel, QGridLayout


class CameraMixin:
    """
    Framing the molecule, keeping the view across cube switches, and the
    standard views of the Camera panel.
    """

    # ── Camera framing (molecule-scale, independent of isosurface) ────────────

    def _atom_bounds(self, padding=1.25):
        """
        Bounding box enclosing the current cube's atom spheres (using the same
        per-theme display radius used for rendering). Used to frame the camera
        on the molecule's own physical size — sphere radii, bond lengths —
        rather than the isosurface, whose extent varies a lot between orbitals.
        """
        cube   = self.cubes[self.current_cube_index]
        coords = np.asarray(cube['coordinates'], dtype=float).reshape(-1, 3)
        if len(coords) == 0:
            return None
        radii  = np.array([self._atom_display_radius(an) for an in cube['atoms']])
        mins   = (coords - radii[:, None]).min(axis=0)
        maxs   = (coords + radii[:, None]).max(axis=0)
        center = (mins + maxs) / 2
        half   = np.maximum((maxs - mins) / 2 * padding, 0.5)
        return (
            center[0] - half[0], center[0] + half[0],
            center[1] - half[1], center[1] + half[1],
            center[2] - half[2], center[2] + half[2],
        )

    def _molecule_center(self):
        """
        The one reference centre for camera framing: the middle of the atom
        spheres' bounding box (the point _fit_camera_to_atoms centres on).
        Standard views focus here too, so a view change followed by an export
        does not shift the molecule. None when the cube has no atoms.
        """
        bounds = self._atom_bounds()
        if bounds is None:
            return None
        return np.array([(bounds[0] + bounds[1]) / 2,
                         (bounds[2] + bounds[3]) / 2,
                         (bounds[4] + bounds[5]) / 2])

    def _overflow_points(self):
        """
        World points that must stay inside the frame: every vertex of the
        visible isosurface lobes, plus the bounding-box corners of every other
        visible actor (atoms, bonds, selection highlights, measurements).

        Lobes use their actual vertices because a lobe's axis-aligned box can
        reach well past its silhouette in oblique views; projecting the box
        corners zoomed out about 20% further than needed for a diffuse orbital.
        """
        lobe_actors = [a for a in (self.pos_actor, self.neg_actor,
                                   self.pos_wire_actor, self.neg_wire_actor) if a is not None]
        chunks = [mesh.points for mesh, actor in ((self.pos_mesh, self.pos_actor),
                                                  (self.neg_mesh, self.neg_actor))
                  if mesh is not None and actor is not None
                  and actor.GetVisibility() and mesh.n_points]

        actors = self.plotter.renderer.GetActors()
        actors.InitTraversal()
        actor = actors.GetNextActor()
        while actor is not None:
            if actor.GetVisibility() and not any(actor is la for la in lobe_actors):
                b = actor.GetBounds()
                if b is not None and all(np.isfinite(b)) and b[1] >= b[0]:
                    chunks.append(np.array([(x, y, z) for x in b[0:2]
                                            for y in b[2:4] for z in b[4:6]]))
            actor = actors.GetNextActor()
        return np.vstack(chunks) if chunks else np.empty((0, 3))

    def _scene_overflow_zoom(self, margin=0.97):
        """
        Given the camera as currently set (orientation + distance already
        fixed by _fit_camera_to_atoms), compute how far to additionally zoom
        out (<=1.0) so everything visible stays within the frame. Since
        orbitals can extend well past the atoms themselves, fitting to atoms
        alone can otherwise clip the isosurface at the image edges.

        Projects _overflow_points() through the camera's world-to-normalized-
        device matrix (camera_utils.overflow_zoom). The aspect ratio is the
        renderer's own (GetTiledAspectRatio), which stays correct for a
        renderer that covers only part of the window. `margin` (<1) leaves a
        small border. Returns 1.0 (no change) if everything already fits.
        """
        renderer = self.plotter.renderer
        points = self._overflow_points()
        if len(points) == 0:
            return 1.0
        cam = renderer.GetActiveCamera()
        near, far = cam.GetClippingRange()
        m = cam.GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), near, far)
        proj = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
        return camera_utils.overflow_zoom(points, proj, margin)

    def _fit_camera_to_atoms(self, zoom=1.0, dynamic=False, margin=0.97):
        """
        Zoom/pan the camera to frame the molecule's atoms, leaving whatever
        orientation is currently set untouched (vtkRenderer.ResetCamera with
        an explicit bounds argument only adjusts distance/parallel-scale
        along the current view direction). Call this instead of a bare
        reset_camera() so exported images stay at a fixed physical scale
        across orbitals of the same molecule, instead of zooming in/out with
        the isosurface's size.

        `zoom` scales the fitted view afterwards (vtkCamera.Zoom: >1 zooms
        in, <1 zooms out) without touching the viewpoint/orientation.
        `dynamic=True` additionally computes (via _scene_overflow_zoom) how
        far the current orbital's isosurface overflows the atom-fit frame
        and zooms out just enough to bring it fully into view — e.g. the
        save/export paths use this so nothing is clipped at the image edges,
        without zooming out further than necessary for compact orbitals.
        """
        bounds = self._atom_bounds()
        if bounds is not None:
            self.plotter.renderer.ResetCamera(bounds)
        else:
            self.plotter.renderer.ResetCamera()   # no atoms: frame whatever is visible
        if dynamic:
            self.plotter.render()
            zoom = min(zoom, self._scene_overflow_zoom(margin=margin))
        if zoom != 1.0:
            self.plotter.renderer.GetActiveCamera().Zoom(zoom)
        self._ensure_camera_clears_scene()
        self.plotter.renderer.ResetCameraClippingRange()

    def _ensure_camera_clears_scene(self):
        """
        Push the camera back far enough that the full visible scene (the
        isosurface included, which regularly extends well past the
        atom-only bounds used for framing) can't poke through the near
        clipping plane. Under orthographic projection the camera's distance
        no longer affects apparent size — only ParallelScale does — so this
        is "free": moving it back doesn't change how large anything looks,
        it just stops a lobe pointing toward the viewer from being clipped
        away (which otherwise makes the isosurface vanish as it rotates to
        face the camera).

        ResetCameraClippingRange() alone cannot do this: geometry behind the
        camera's position stays clipped however the near plane is set
        (measured off-screen with VTK 9.6: a sphere 5 units behind the camera
        rendered 0 pixels after a clipping-range reset).

        The camera moves only along its view direction, so the orientation,
        focal point and parallel scale are unchanged. It ends up at least
        1.5x the scene diagonal from the focal point, and at least half a
        diagonal in front of every corner of the scene's bounding box; the
        second rule matters when the view has been panned so the focal point
        lies outside the scene.
        """
        renderer = self.plotter.renderer
        bounds = renderer.ComputeVisiblePropBounds()
        if bounds is None or not all(np.isfinite(b) for b in bounds) or bounds[1] < bounds[0]:
            return
        xmin, xmax, ymin, ymax, zmin, zmax = bounds
        diag = math.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2)
        if diag <= 0:
            return
        cam   = renderer.GetActiveCamera()
        focal = np.array(cam.GetFocalPoint())
        pos   = np.array(cam.GetPosition())
        offset = pos - focal
        dist   = np.linalg.norm(offset)
        direction = offset / dist if dist > 1e-9 else np.array([0.0, 0.0, 1.0])
        corners = np.array([(x, y, z) for x in (xmin, xmax)
                            for y in (ymin, ymax) for z in (zmin, zmax)])
        farthest_toward_camera = float(((corners - focal) @ direction).max())
        min_dist = max(diag * 1.5, farthest_toward_camera + diag * 0.5)
        if dist < min_dist:
            cam.SetPosition(*(focal + direction * min_dist))

    # ── Camera state (contract in camera_utils) ───────────────────────────────

    def _restore_camera(self, state):
        """Apply a camera-state dict, then recompute only the clipping range."""
        camera_utils.apply_camera_state(self.plotter.renderer.GetActiveCamera(), state)
        self.plotter.renderer.ResetCameraClippingRange()

    @contextmanager
    def _preserved_camera(self):
        """
        Run a temporary camera change (export framing) and put the live camera
        back afterwards, zoom and projection included, even if it fails.
        """
        state = camera_utils.capture_camera_state(self.plotter.renderer.GetActiveCamera())
        try:
            yield
        finally:
            self._restore_camera(state)
            self.plotter.render()

    def _init_camera(self):
        """
        Startup viewpoint: look down +x, then turn 30° about the vertical and
        tilt up 20°. Setting camera_position marks PyVista's camera as set, so
        later add_mesh calls never reset it; that is why a viewer that starts
        empty frames its first cube in switch_cube instead.
        """
        self.plotter.camera_position = "yz"
        self.plotter.camera.azimuth   = 30
        self.plotter.camera.elevation = 20
        if self.cubes:
            # Re-fit zoom to the molecule's atoms, not the isosurface that
            # camera_position's implicit reset just fit to — otherwise the
            # very first orbital's isosurface size sets the scale for the
            # whole session (or, run standalone per cube file, for the export).
            self._frame_initial_view()

    def _frame_initial_view(self):
        """
        Fit the camera to the first molecule shown. It runs once per session:
        at startup when cubes are given on the command line, otherwise when
        the first cube is loaded from the GUI. Later loads and cube switches
        keep the user's view; fit_view() refits on request.
        """
        self._fit_camera_to_atoms()
        self._camera_framed = True

    def fit_view(self):
        """Camera panel 'Fit View': frame the molecule and its whole isosurface."""
        if not self.cubes:
            return
        self._fit_camera_to_atoms(dynamic=True)
        self.plotter.render()

    # ── Camera presets ────────────────────────────────────────────────────────

    # Direction from the molecule to the camera, and the view-up, per preset.
    # 'Oblique' was labelled 'Perspective' in v1.0.0; the projection has always
    # been orthographic, it is only an angled viewpoint.
    CAMERA_PRESETS = {
        'Front':   dict(direction=(0, -1, 0), up=(0, 0, 1)),
        'Back':    dict(direction=(0, 1, 0),  up=(0, 0, 1)),
        'Top':     dict(direction=(0, 0, 1),  up=(0, 1, 0)),
        'Bottom':  dict(direction=(0, 0, -1), up=(0, 1, 0)),
        'Left':    dict(direction=(-1, 0, 0), up=(0, 0, 1)),
        'Right':   dict(direction=(1, 0, 0),  up=(0, 0, 1)),
        'Oblique': dict(direction=(6, -8, 5), up=(0, 0, 1)),
    }

    def set_camera_preset(self, preset):
        """
        Turn the camera to a standard orientation around the molecule centre.

        Orientation only: the zoom (parallel scale) and projection are kept,
        so switching views never changes how large the molecule looks. The
        camera panel's 'Fit View' refits on request. The camera is then moved
        back if needed so no part of the scene is behind it.
        """
        view = self.CAMERA_PRESETS.get(preset)
        if view is None or not self.cubes:
            return
        center = self._molecule_center()
        if center is None:
            return
        cam = self.plotter.renderer.GetActiveCamera()
        direction = np.array(view['direction'], dtype=float)
        direction /= np.linalg.norm(direction)
        cam.SetFocalPoint(*center)
        cam.SetPosition(*(center + direction * max(cam.GetDistance(), 1.0)))
        cam.SetViewUp(*view['up'])
        self._ensure_camera_clears_scene()
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    # ── Camera panel ──────────────────────────────────────────────────────────

    def _build_camera_content(self, parent):
        lay = QVBoxLayout(parent); lay.setContentsMargins(14,12,14,14); lay.setSpacing(10)
        lay.addWidget(QLabel("<b>Standard Views</b>"))
        grid = QGridLayout()
        for i, p in enumerate(self.CAMERA_PRESETS):
            btn = QPushButton(p); btn.setFixedHeight(30)
            btn.setToolTip("Turn to this view; the zoom is kept")
            btn.clicked.connect(lambda _, pr=p: self.set_camera_preset(pr))
            grid.addWidget(btn, i//4, i%4)
        fit_btn = QPushButton("Fit View"); fit_btn.setFixedHeight(30)
        fit_btn.setToolTip("Frame the molecule and the whole isosurface "
                           "(the framing saved images use)")
        fit_btn.clicked.connect(self.fit_view)
        grid.addWidget(fit_btn, len(self.CAMERA_PRESETS)//4, len(self.CAMERA_PRESETS)%4)
        lay.addLayout(grid)
