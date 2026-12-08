"""
The 3D scene of the current cube.

SceneMixin is one part of MultiCubeVisualizer (ChemInsight3D.py),
which inherits it; its methods use the viewer's state through self.
"""
import numpy as np
import pyvista as pv
import vtk
import os
import math
from itertools import combinations
from rendering import camera as camera_utils
from rendering import appearance as appearance
import cube_store
from rendering import mesh as mesh_rendering
from analysis import isosurface_fraction as isosurface_fraction
from PyQt5.QtWidgets import QMessageBox
from PyQt5.QtCore import QTimer, QSignalBlocker
from .common import (
    GRID_LINES_PER_AXIS, LABEL_MARGIN_PX, MESH_LINE_COLOR, MESH_LINE_OPACITY,
    MESH_LINE_WIDTH, _hex_to_rgb255, _join_meshes, _sphere_mesh, _tube_mesh,
    is_open_surface, pad_grid_with_zeros, space_filling_radius,
    build_cartesian_grid_lines
)


class SceneMixin:
    """
    Reading cubes, the isosurface lobes, atoms, bonds, atom labels, the title,
    the isovalue, switching cubes and the cube animation.
    """

    # ── Cube I/O ──────────────────────────────────────────────────────────────

    def read_cube(self, fname):
        """
        Parse a .cube file into a plain cube dict (cube_store.parse_cube_file
        reads the values in chunks straight into NumPy). The caller turns it
        into a CubeRecord, which moves the grid to the disk-backed store.
        """
        parsed = cube_store.parse_cube_file(fname)
        coord_lines = parsed.pop('coord_lines')
        self.unit_bohr = parsed['unit_bohr']
        parsed['bonds'] = self._detect_bonds(coord_lines, parsed['unit_bohr'])
        return parsed

    def _detect_bonds(self, coord_lines, unit_bohr):
        atoms = [{'an': p[0], 'xyz': (p[1], p[2], p[3])} for p in coord_lines]
        bonds = []
        for i, j in combinations(range(len(atoms)), 2):
            a1, a2 = atoms[i], atoms[j]
            e1 = self.ELEMENT_DATA.get(a1['an'])
            e2 = self.ELEMENT_DATA.get(a2['an'])
            if not e1 or not e2:
                continue
            thresh = 1.15 * (e1[2] + e2[2])
            if unit_bohr:
                thresh /= 0.529177
            x1, y1, z1 = a1['xyz']; x2, y2, z2 = a2['xyz']
            d = math.sqrt((x1-x2)**2 + (y1-y2)**2 + (z1-z2)**2)
            if d <= thresh:
                bonds.append(dict(an1=a1['an'], an2=a2['an'],
                                  c1=a1['xyz'], c2=a2['xyz']))
        return bonds

    # ── Grid ──────────────────────────────────────────────────────────────────

    def _create_grid(self):
        cube = self.cubes[self.current_cube_index]
        grid = pv.ImageData(dimensions=cube['dimensions'],
                            spacing=cube['spacing'],
                            origin=cube['origin'])
        # The store keeps grids Fortran-ordered, so ravel(order='F') is a view
        # and VTK uses the (possibly memory-mapped) array without a copy; the
        # grid only lives while the isosurfaces are extracted.
        grid.point_data['values'] = np.asarray(cube['data']).ravel(order='F')
        return grid

    # ── Atom radius (native units) ────────────────────────────────────────────

    def _atom_display_radius(self, atomic_num):
        """Return display radius in cube-file native units for current theme."""
        cube = self.cubes[self.current_cube_index]
        b2a  = 0.529177 if cube['unit_bohr'] else 1.0
        e    = self.ELEMENT_DATA.get(atomic_num)
        if not e:
            return 0.35 / b2a * self.atom_scale
        vdw, cov, bs_r = e[1], e[2], e[3]
        mode = self.MOLECULE_THEMES[self.current_mol_theme]['mode']
        if mode == 'ball_and_stick':
            r_ang = bs_r                       # per-row display radius
        elif mode == 'space_filling':
            r_ang = space_filling_radius(vdw, cov)   # true VDW radius
        else:
            r_ang = 0.0
        return r_ang / b2a * self.atom_scale

    # ── Lobe rendering ────────────────────────────────────────────────────────

    def _add_lobe(self, mesh, color):
        actor = self.plotter.add_mesh(
            mesh,
            color=color,
            opacity=self.surface_opacity,
            style='surface',
            smooth_shading=True,
            **self.render_style.material('lobe').kwargs(),
            show_scalar_bar=False,
        )
        if is_open_surface(mesh):
            # Seen through the cut, the inside of an open lobe is drawn in
            # the same hue at 60 % brightness so it reads as an interior.
            # Closed lobes keep no back-face property, so translucent ones
            # look exactly as before.
            back = vtk.vtkProperty()
            back.DeepCopy(actor.GetProperty())
            back.SetColor(*(0.6 * c for c in pv.Color(color).float_rgb))
            actor.SetBackfaceProperty(back)
        return actor

    def _add_wireframe_overlay(self, mesh):
        """Continuous Cartesian curves rasterized from the lobe's triangles.

        A surface-bound grid avoids the depth disagreement of independent
        line primitives. The overlay shares the original vertex positions
        and faces; only fragments close to a grid plane are drawn.
        """
        if mesh is None or mesh.n_points == 0:
            return None
        surfaces = [m for m in (self.pos_mesh, self.neg_mesh)
                    if m is not None and m.n_points]
        boxes = np.array([m.bounds for m in surfaces]).reshape(-1, 3, 2)
        bounds = np.column_stack((boxes[:, :, 0].min(axis=0),
                                  boxes[:, :, 1].max(axis=0))).ravel()
        if getattr(self, "safe_render", False):
            # Standard line geometry avoids custom fragment-shader replacements.
            lines = build_cartesian_grid_lines(mesh, GRID_LINES_PER_AXIS, bounds)
            if not lines.n_points:
                return None
            actor = self.plotter.add_mesh(
                lines, color=MESH_LINE_COLOR, line_width=self.mesh_line_width,
                opacity=MESH_LINE_OPACITY, lighting=False, show_scalar_bar=False)
            actor.GetMapper().SetRelativeCoincidentTopologyLineOffsetParameters(-1, -10)
            return actor
        actor = self.plotter.add_mesh(
            pv.PolyData(mesh.points, faces=mesh.faces),
            color=MESH_LINE_COLOR,
            line_width=self.mesh_line_width,
            opacity=MESH_LINE_OPACITY,
            show_scalar_bar=False,
            lighting=False,
        )
        mesh_rendering.apply_cartesian_grid(actor, bounds, GRID_LINES_PER_AXIS,
                                            self.mesh_line_width)
        actor.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(0, -4)
        return actor

    def _rebuild_mesh_overlay(self):
        """Redo the overlay actors from the existing lobe meshes (no re-contouring)."""
        for attr in ('pos_wire_actor', 'neg_wire_actor'):
            actor = getattr(self, attr)
            if actor is not None:
                self.plotter.remove_actor(actor)
                setattr(self, attr, None)
        if self.show_wireframe:
            self.pos_wire_actor = self._add_wireframe_overlay(self.pos_mesh)
            self.neg_wire_actor = self._add_wireframe_overlay(self.neg_mesh)

    # ── Atoms ─────────────────────────────────────────────────────────────────

    def _add_atoms(self):
        """
        Render all atoms as one mesh with a per-point RGB colour array, built
        from a single cached unit sphere (see _sphere_mesh).
        """
        cube  = self.cubes[self.current_cube_index]
        mode  = self.MOLECULE_THEMES[self.current_mol_theme]['mode']
        if mode in ('sticks', 'tubes'):      # tube ends are part of the bond mesh
            return
        b2a = 0.529177 if cube['unit_bohr'] else 1.0

        centres, radii, colours = [], [], []
        analysis_colors = getattr(self, '_analysis_atom_colors', None)
        for atom_idx, (an, pos) in enumerate(zip(cube['atoms'], cube['coordinates'])):
            e = self.ELEMENT_DATA.get(an)
            if not e:
                continue
            symbol, vdw, cov, bs_r, color = e
            centres.append(pos)
            radii.append((vdw if mode == 'space_filling' else bs_r) / b2a * self.atom_scale)
            override = (analysis_colors['colors'][atom_idx]
                        if analysis_colors and analysis_colors.get('cube_id') == cube.get('id')
                        else _hex_to_rgb255(color))
            colours.append(override)
        if not centres:
            return
        combined = _sphere_mesh(np.asarray(centres, dtype=float),
                                np.asarray(radii, dtype=float),
                                np.asarray(colours, dtype=np.uint8))

        actor = self.plotter.add_mesh(
            combined,
            scalars='colors',
            rgb=True,
            smooth_shading=True,
            **self.render_style.material('atom').kwargs(),
            show_scalar_bar=False,
        )
        self.atom_actors.append(actor)

    # ── Bonds ─────────────────────────────────────────────────────────────────

    def _add_bonds(self):
        """
        Render all half-bond cylinders as one mesh with per-point colours,
        built from a single cached unit tube (see _tube_mesh). In Tubes mode
        the mesh also holds a sphere of the tube radius on every atom, so the
        rounded ends share the bonds' material exactly.
        """
        cube  = self.cubes[self.current_cube_index]
        theme = self.MOLECULE_THEMES[self.current_mol_theme]
        brad  = theme['bond_radius_A']
        if brad <= 0:
            return
        b2a  = 0.529177 if cube['unit_bohr'] else 1.0
        r    = brad / b2a * self.bond_scale
        mode = theme['mode']

        starts, ends, colours = [], [], []

        for bond in cube['bonds']:
            e1 = self.ELEMENT_DATA.get(bond['an1'])
            e2 = self.ELEMENT_DATA.get(bond['an2'])
            if not e1 or not e2:
                continue
            cov1, col1 = e1[2], e1[4]
            cov2, col2 = e2[2], e2[4]
            frac = 0.5 if mode == 'tubes' else cov1 / (cov1 + cov2)
            p1   = np.array(bond['c1']); p2 = np.array(bond['c2'])
            mid  = p1 + (p2 - p1) * frac

            if mode == 'sticks':
                direction = p2 - p1
                length    = np.linalg.norm(direction)
                if length < 1e-6: continue
                unit = direction / length
                ext  = r * 1.5
                segs = [(p1 - unit*ext, mid, col1),
                        (mid, p2 + unit*ext, col2)]
            else:
                segs = [(p1, mid, col1), (mid, p2, col2)]

            for start, end, col in segs:
                if np.linalg.norm(end - start) < 1e-6:
                    continue
                starts.append(start); ends.append(end)
                colours.append(_hex_to_rgb255(col))

        ends_mesh = None
        if mode == 'tubes':
            centres, end_colours = [], []
            for an, pos in zip(cube['atoms'], cube['coordinates']):
                e = self.ELEMENT_DATA.get(an)
                if e:
                    centres.append(pos)
                    end_colours.append(_hex_to_rgb255(e[4]))
            if centres:
                ends_mesh = _sphere_mesh(np.asarray(centres, dtype=float),
                                         np.full(len(centres), r),
                                         np.asarray(end_colours, dtype=np.uint8))

        if not starts and ends_mesh is None:
            return
        combined = ends_mesh
        if starts:
            combined = _tube_mesh(np.asarray(starts, dtype=float), np.asarray(ends, dtype=float),
                                  r, np.asarray(colours, dtype=np.uint8))
            if ends_mesh is not None:
                combined = _join_meshes(combined, ends_mesh)
        actor = self.plotter.add_mesh(
            combined, scalars='colors', rgb=True,
            smooth_shading=True,
            **self.render_style.material('bond').kwargs(),
            show_scalar_bar=False,
        )
        self.bond_actors.append(actor)

    # ── Atom labels ───────────────────────────────────────────────────────────

    def _add_atom_labels(self):
        """
        One billboard label per atom, built on the main thread (VTK objects
        are never created or changed from worker threads). Each label sits a
        few pixels above its atom as drawn; _update_atom_label_offsets keeps
        it there when atom size, representation, zoom or window size change.
        """
        cube     = self.cubes[self.current_cube_index]
        renderer = self.plotter.renderer
        fg       = self._label_color()
        self._label_atom_indices = []
        for i, (an, pos) in enumerate(zip(cube['atoms'], cube['coordinates'])):
            e = self.ELEMENT_DATA.get(an)
            symbol = e[0] if e else f"X{an}"
            actor = vtk.vtkBillboardTextActor3D()
            actor.SetInput(f"{symbol}{i+1}")
            actor.SetPosition(*pos)
            tp = actor.GetTextProperty()
            tp.SetFontFamilyToArial()
            tp.SetFontSize(13)
            tp.SetBold(True)
            tp.SetItalic(False)
            tp.SetColor(*fg)
            tp.SetShadow(True)
            tp.SetShadowOffset(1, -1)
            tp.SetJustificationToCentered()
            tp.SetVerticalJustificationToBottom()
            renderer.AddActor(actor)
            self.atom_label_actors.append(actor)
            self._label_atom_indices.append(i)
        self._update_atom_label_offsets(force=True)

    def _rendered_atom_radius(self, atomic_number, b2a):
        """Radius of the atom as drawn now, in cube units (sticks, tubes: the bond end)."""
        theme = self.MOLECULE_THEMES[self.current_mol_theme]
        if theme['mode'] in ('sticks', 'tubes'):
            return theme['bond_radius_A'] * self.bond_scale / b2a
        return self._atom_display_radius(atomic_number)

    def _update_atom_label_offsets(self, force=False):
        """
        Raise each label LABEL_MARGIN_PX above its atom's rendered sphere, in
        pixels at the current zoom. Runs at the start of every frame (render-
        window observer) but only recomputes when something that changes the
        spheres' on-screen size has changed: zoom or camera distance, window
        size, atom size, bond size, representation or the shown cube.
        """
        if not (self.atom_label_actors or self.bond_order_actors) or not self.cubes:
            return
        renderer = self.plotter.renderer
        cam = renderer.GetActiveCamera()
        dop = np.array(cam.GetDirectionOfProjection(), dtype=float)
        if cam.GetParallelProjection():
            view = (round(cam.GetParallelScale(), 9),)
        else:
            view = (cam.GetPosition(), cam.GetFocalPoint(), cam.GetViewAngle())
        key = (view, tuple(renderer.GetSize()), self.atom_scale, self.bond_scale,
               self.current_mol_theme, self.current_cube_index, len(self.atom_label_actors),
               len(self.bond_order_actors))
        if self.bond_order_actors:
            # Bond-order labels also move with the view direction and the lobes.
            key += (tuple(np.round(dop, 6)), id(self.pos_mesh), id(self.neg_mesh))
        if not force and key == self._label_offset_key:
            return
        self._label_offset_key = key
        cube = self.cubes[self.current_cube_index]
        b2a  = 0.529177 if cube['unit_bohr'] else 1.0
        # Screen-vertical direction in world space: the view-up with its
        # component along the view direction removed (VTK does not keep them
        # perpendicular; the raw view-up made spheres measure ~6 % too small).
        up = np.array(cam.GetViewUp(), dtype=float)
        up = up - np.dot(up, dop) * dop
        norm = np.linalg.norm(up)
        up = up / norm if norm > 1e-9 else np.array([0.0, 1.0, 0.0])
        coord = vtk.vtkCoordinate()
        coord.SetCoordinateSystemToWorld()
        for actor, i in zip(self.atom_label_actors, self._label_atom_indices):
            pos = np.asarray(cube['coordinates'][i], dtype=float)
            radius = self._rendered_atom_radius(cube['atoms'][i], b2a)
            coord.SetValue(*pos)
            centre_y = coord.GetComputedDoubleDisplayValue(renderer)[1]
            coord.SetValue(*(pos + up * radius))
            top_y = coord.GetComputedDoubleDisplayValue(renderer)[1]
            actor.SetDisplayOffset(0, max(int(math.ceil(abs(top_y - centre_y) + LABEL_MARGIN_PX)), 8))

        # Bond-order labels sit just above the bond as drawn: the tube radius
        # (or, with no tubes, the larger atom) in pixels plus the margin.
        # They are anchored on the front of the scene's bounding sphere,
        # straight in front of their bond: under the viewer's parallel
        # projection that is the same spot on screen, but nothing (lobes,
        # atoms) can hide them.
        theme = self.MOLECULE_THEMES[self.current_mol_theme]
        coords = np.asarray(cube['coordinates'], dtype=float).reshape(-1, 3)
        centre, scene_radius = self._scene_sphere(coords)
        front = cam.GetParallelProjection()
        for actor, (i, j) in zip(self.bond_order_actors, self._bond_label_pairs):
            if theme['mode'] != 'space_filling' and theme['bond_radius_A'] > 0:
                radius = theme['bond_radius_A'] * self.bond_scale / b2a
            else:
                radius = max(self._rendered_atom_radius(cube['atoms'][i], b2a),
                             self._rendered_atom_radius(cube['atoms'][j], b2a))
            mid = (coords[i] + coords[j]) / 2
            coord.SetValue(*mid)
            centre_y = coord.GetComputedDoubleDisplayValue(renderer)[1]
            coord.SetValue(*(mid + up * radius))
            top_y = coord.GetComputedDoubleDisplayValue(renderer)[1]
            actor.SetDisplayOffset(0, max(int(math.ceil(abs(top_y - centre_y) + LABEL_MARGIN_PX)), 6))
            if front:
                ahead = float(np.dot(mid - centre, dop)) + 1.02 * scene_radius
                actor.SetPosition(*(mid - dop * ahead))
            else:
                actor.SetPosition(*mid)

    def _scene_sphere(self, coords):
        """Centre and radius of a sphere holding the atoms and the drawn lobes."""
        points = [coords]
        for mesh in (self.pos_mesh, self.neg_mesh):
            if mesh is not None and mesh.n_points:
                b = mesh.bounds
                points.append(np.array([[b[0], b[2], b[4]], [b[1], b[3], b[5]]]))
        points = np.vstack(points)
        lo, hi = points.min(axis=0), points.max(axis=0)
        centre = (lo + hi) / 2
        theme = self.MOLECULE_THEMES[self.current_mol_theme]
        pad = max(theme.get('bond_radius_A', 0.0), 2.0)           # room for atom spheres
        return centre, float(np.linalg.norm(hi - lo)) / 2 + pad

    # ── Title ─────────────────────────────────────────────────────────────────

    def _title_color(self):
        return 'black' if self.background_color == 'white' else 'white'

    def _update_title(self):
        if self.title_actor:
            self.plotter.remove_actor(self.title_actor); self.title_actor = None
        text = (
            f"{os.path.basename(self.cube_files[self.current_cube_index])}\n"
            f"Isovalue: {'' if self._surface_map() else chr(0xb1)}{self.current_isovalue:.4f}  |  "
            f"{self.current_mol_theme}  |  Opacity: {self.surface_opacity:.2f}"
        )
        self.title_actor = self.plotter.add_text(
            text, position='upper_right', font_size=11, color=self._title_color()
        )

    # ── Drawing the scene ─────────────────────────────────────────────────────

    def _clear_actors(self):
        self.plotter.remove_actor('analysis-selected-points')
        for attr in ('pos_actor', 'neg_actor', 'pos_wire_actor',
                     'neg_wire_actor', 'title_actor', 'population_actor'):
            a = getattr(self, attr)
            if a:
                self.plotter.remove_actor(a); setattr(self, attr, None)
        for a in (self.atom_actors + self.bond_actors + self.atom_label_actors
                  + self.bond_order_actors):
            self.plotter.remove_actor(a)
        self.atom_actors = []; self.bond_actors = []; self.atom_label_actors = []
        self.bond_order_actors = []
        self._remove_surface_map_bar()
        for a in self.selected_atom_highlights:
            self.plotter.remove_actor(a)
        self.selected_atom_highlights = []

    @staticmethod
    def _contour_lobes(grid, value, close=False):
        """
        The positive and negative isosurfaces at +/-value, both facing outward.

        VTK's contour filter orients every surface toward decreasing values:
        outward for the positive lobe but inward for the negative one (none
        of its normals pointed outward when measured). Two-sided lighting
        hides that, but back-face shading would paint the negative lobe's
        outside as its inside, so flip it to match the positive lobe.

        close=True first pads the grid with one layer of zeros, so a lobe
        cut by the cube boundary comes out closed, with a flat face showing
        where the box truncated it.
        """
        if close:
            grid = pad_grid_with_zeros(grid)
        pos = grid.contour([value])
        neg = grid.contour([-value])
        if neg.n_cells:
            neg = neg.flip_faces()
        return pos, neg

    def _report_open_lobes(self):
        """Warn in the status bar when an isosurface runs into the cube boundary."""
        self.open_lobes = any(is_open_surface(m) for m in (self.pos_mesh, self.neg_mesh))
        if self.main_window is None:
            return
        if self.open_lobes:
            self.main_window.statusBar().showMessage(
                "The isosurface reaches the edge of the cube grid and is cut open. "
                "Raise the isovalue, use a larger grid margin, or turn on "
                "'Close lobes at cube boundary' (Appearance).", 10000)
        else:
            self.main_window.statusBar().clearMessage()

    def toggle_close_open_lobes(self, state):
        self.close_open_lobes = bool(state)
        if self.cubes:
            self.update_visualization()
            self.plotter.render()

    def _draw_lobes(self, value):
        """
        Contour the current cube at +/-value and add the lobe actors. A cube
        coloured by another cube (cube['surface_map']) gets only its +value
        surface, coloured by the other cube's values on it.
        """
        self._remove_surface_map_bar()
        grid = self._create_grid()
        self.pos_mesh, self.neg_mesh = self._contour_lobes(
            grid, value, close=self.close_open_lobes)
        mapping = self._surface_map()
        if mapping is not None:
            self.neg_mesh = pv.PolyData()
        self._report_open_lobes()
        if mapping is None:
            self.pos_actor = self._add_lobe(self.pos_mesh, self.lobe_pos_color)
            self.neg_actor = self._add_lobe(self.neg_mesh, self.lobe_neg_color)
        else:
            source, settings = mapping
            self.pos_mesh = self._sample_surface_map(self.pos_mesh, source)
            self.pos_actor = self._add_mapped_surface(self.pos_mesh, settings)
            self.neg_actor = None
        if self.show_wireframe:
            self.pos_wire_actor = self._add_wireframe_overlay(self.pos_mesh)
            self.neg_wire_actor = self._add_wireframe_overlay(self.neg_mesh)

    def update_visualization(self):
        self._apply_pinned_isovalue()
        self._clear_actors()
        self._draw_lobes(self.current_isovalue)
        self._add_bonds()
        self._add_atoms()
        if self.show_atom_labels:
            self._add_atom_labels()
        self._add_bond_order_labels()
        self._update_selected_highlights()
        self._update_title()
        self._update_population_overlay()
        self.refresh_metadata()
        self.plotter.render()

    # ── Isovalue ──────────────────────────────────────────────────────────────

    def _ensure_isovalue_timer(self):
        if self._isovalue_timer is None:
            self._isovalue_timer = QTimer(self.main_window)
            self._isovalue_timer.setSingleShot(True)
            self._isovalue_timer.timeout.connect(self._apply_pending_isovalue)

    def _on_isovalue_slider_changed(self, slider_value):
        value = slider_value / 10000.0
        self._pending_isovalue = value
        if self.isovalue_edit:
            self.isovalue_edit.setText(f"{value:.4f}")
        self._ensure_isovalue_timer()
        self._isovalue_timer.start(self._isovalue_debounce_ms)

    def _apply_pending_isovalue(self):
        if self._pending_isovalue is None:
            return
        value = self._pending_isovalue
        self._pending_isovalue = None
        self.update_isovalue(value)

    def update_isovalue(self, value):
        self._pending_isovalue = None
        if isinstance(value, str):
            try: value = float(value)
            except ValueError: return
        max_val = self._cubes_max()
        value   = float(np.clip(value, 1e-5, max_val))
        self.current_isovalue = value
        if self.isovalue_edit:
            try:
                if abs(float(self.isovalue_edit.text()) - value) > 1e-5:
                    self.isovalue_edit.setText(f"{value:.4f}")
            except ValueError:
                self.isovalue_edit.setText(f"{value:.4f}")
        if self.isovalue_slider:
            self.isovalue_slider.blockSignals(True)
            self.isovalue_slider.setValue(int(value * 10000))
            self.isovalue_slider.blockSignals(False)
        if self.cubes and self.cubes[self.current_cube_index].get('isovalue') is not None:
            self.cubes[self.current_cube_index]['isovalue'] = value     # this cube's own
        for attr in ('pos_actor', 'neg_actor', 'pos_wire_actor', 'neg_wire_actor'):
            a = getattr(self, attr)
            if a: self.plotter.remove_actor(a); setattr(self, attr, None)
        self._draw_lobes(value)
        # A lower isovalue can make the isosurface balloon out well past
        # where the camera was previously positioned — push it back if
        # needed (distance-only, doesn't change apparent size/framing).
        self._ensure_camera_clears_scene()
        self.plotter.renderer.ResetCameraClippingRange()
        self._update_title()
        self._update_population_overlay()
        self.refresh_metadata()
        self.plotter.render()

    # ── Isovalue: enclosed share, widgets, per-cube isovalues ─────────────────

    def _iso_weight_for(self, index):
        """
        'orbital' (psi^2) or 'density' (|rho|): how the enclosed share of cube
        index is measured. The cube's own 'iso_weight' (set for computed
        orbitals and densities, MO cube files, or by the user) wins over the
        guess from its sign and name.
        """
        cube = self.cubes[index]
        explicit = cube.get('iso_weight')
        if explicit in isosurface_fraction.WEIGHTS:
            return explicit
        d = cube['data']
        dmin = cube['data_min'] if 'data_min' in cube else float(np.min(d))
        dmax = cube['data_max'] if 'data_max' in cube else float(np.max(d))
        return isosurface_fraction.guess_weight(dmin, dmax, os.path.basename(self.cube_files[index]))

    def set_iso_weight(self, index, weight):
        """Measure cube index as 'orbital' or 'density', or None to go back to guessing."""
        if weight not in isosurface_fraction.WEIGHTS and weight is not None:
            raise ValueError(f"Unknown weight {weight!r}")
        self.cubes[index]['iso_weight'] = weight
        if index == self.current_cube_index:
            self.refresh_metadata()

    def _sync_isovalue_widgets(self):
        if self.isovalue_edit:
            self.isovalue_edit.setText(f"{self.current_isovalue:.4f}")
        if self.isovalue_slider:
            with QSignalBlocker(self.isovalue_slider):
                self.isovalue_slider.setValue(int(self.current_isovalue * 10000))

    def _apply_pinned_isovalue(self):
        """
        Use the current cube's own isovalue when it has one; coming back to a
        cube without one restores the isovalue that was in use before.
        """
        if not self.cubes:
            return
        pinned = self.cubes[self.current_cube_index].get('isovalue')
        if pinned is not None:
            if not self._on_pinned_cube:
                self._unpinned_isovalue = self.current_isovalue
            self._on_pinned_cube = True
            self.current_isovalue = float(pinned)
            self._sync_isovalue_widgets()
        elif self._on_pinned_cube:
            self._on_pinned_cube = False
            self.current_isovalue = self._unpinned_isovalue
            self._sync_isovalue_widgets()

    # ── Switching cubes ───────────────────────────────────────────────────────

    def switch_cube(self, index):
        # Snapshot the full camera state before rebuilding the scene
        saved_camera = camera_utils.capture_camera_state(
            self.plotter.renderer.GetActiveCamera())

        # Clear selection state fully before switching
        self.selected_atoms = []
        for a in self.selected_atom_highlights:
            self.plotter.remove_actor(a)
        self.selected_atom_highlights = []
        if self.selection_label:
            self.selection_label.setText("No atoms selected.")
        if self.measurement_label:
            self.measurement_label.setText("")
        if self.selected_atoms_list_widget:
            self.selected_atoms_list_widget.clear()
        self._clear_measurement_actors()

        self.current_cube_index = index
        cube = self.cubes[index]
        colors = cube.get('contour_colors')
        if isinstance(colors, dict):
            positive = appearance._rgb(colors.get('positive_rgb'))
            negative = appearance._rgb(colors.get('negative_rgb'))
        else:
            positive = negative = None
        self.lobe_pos_color = positive if positive is not None else self._base_lobe_pos_color
        self.lobe_neg_color = negative if negative is not None else self._base_lobe_neg_color
        self.lobe_palette = appearance.palette_for_colors(self.lobe_pos_color, self.lobe_neg_color)
        self._sync_appearance_widgets()
        details = self.cubes[index].get('source_details') if self.cubes else None
        if details is not self.source_details:
            self._set_source_details(details)
        self._follow_population_to_current_cube()
        self.update_visualization()

        # The first cube shown in an empty viewer has no view worth keeping
        # (the startup camera was set before any actors existed), so frame it.
        if not self._camera_framed:
            self._frame_initial_view()
            self.plotter.render()
            return

        # Restore camera exactly — this keeps the same viewpoint (including
        # any manual zoom) regardless of where the new cube's atoms happen to
        # sit in world space. Saved images always re-fit to the atoms
        # separately at export time (see _fit_camera_to_atoms), so the live
        # interactive view here is left entirely under the user's control.
        camera_utils.apply_camera_state(self.plotter.renderer.GetActiveCamera(), saved_camera)
        # Under orthographic projection, distance doesn't affect apparent
        # size (only ParallelScale does) — so pushing the camera back if the
        # new cube's isosurface is bigger than the old one is "free": it
        # can't disturb the view the user just had, it only prevents a lobe
        # that now pokes past where the camera used to be from getting
        # clipped by the near plane and vanishing.
        self._ensure_camera_clears_scene()
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    # ── Animation ─────────────────────────────────────────────────────────────

    def _anim_step(self):
        """Advance to the next cube, wrapping around."""
        next_idx = (self.current_cube_index + 1) % len(self.cubes)
        self.cube_list.setCurrentRow(next_idx)   # triggers switch_cube via signal

    def toggle_animation(self):
        if len(self.cubes) < 2:
            QMessageBox.information(self.main_window, "Animation",
                                    "Load at least 2 cube files to animate.")
            return
        if self.anim_playing:
            self.anim_timer.stop()
            self.anim_playing = False
            self.play_btn.setText("▶  Play")
        else:
            if self.anim_timer is None:
                self.anim_timer = QTimer()
                self.anim_timer.timeout.connect(self._anim_step)
            self.anim_timer.start(int(self.anim_spf * 1000))
            self.anim_playing = True
            self.play_btn.setText("⏹  Stop")

    def set_anim_spf(self, slider_value):
        """Slider 1–50 maps to 0.1–5.0 seconds per frame (step 0.1 s)."""
        self.anim_spf = slider_value / 10.0
        if self.spf_label:
            self.spf_label.setText(f"{self.anim_spf:.1f} s / frame")
        if self.anim_playing and self.anim_timer:
            self.anim_timer.setInterval(int(self.anim_spf * 1000))
