"""
Atom picking and geometry measurements.

MeasureMixin is one part of MultiCubeVisualizer (ChemInsight3D.py),
which inherits it; its methods use the viewer's state through self.
"""
import numpy as np
import pyvista as pv
import vtk
import math
from PyQt5.QtWidgets import QVBoxLayout, QHBoxLayout, QPushButton, QLabel
from viewer_common import ATOM_SPHERE_RESOLUTION


class MeasureMixin:
    """
    Clicking atoms in the viewport, bond lengths, angles and dihedrals, and
    their annotations in the scene.
    """

    # ── Geometry measurement helpers ──────────────────────────────────────────

    @staticmethod
    def _bond_length(p1, p2):
        return float(np.linalg.norm(p2 - p1))

    @staticmethod
    def _bond_angle(p1, p2, p3):
        """Angle at p2 in degrees."""
        v1 = p1 - p2; v2 = p3 - p2
        cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
        return math.degrees(math.acos(float(np.clip(cos_a, -1, 1))))

    @staticmethod
    def _dihedral_angle(p1, p2, p3, p4):
        """Dihedral (torsion) angle p1-p2-p3-p4 in degrees."""
        b1 = p2 - p1; b2 = p3 - p2; b3 = p4 - p3
        n1 = np.cross(b1, b2); n2 = np.cross(b2, b3)
        n1 /= (np.linalg.norm(n1) + 1e-12)
        n2 /= (np.linalg.norm(n2) + 1e-12)
        m1 = np.cross(n1, b2 / (np.linalg.norm(b2) + 1e-12))
        x  = np.dot(n1, n2)
        y  = np.dot(m1, n2)
        return math.degrees(math.atan2(float(y), float(x)))

    # ── Atom picking ──────────────────────────────────────────────────────────

    def _on_left_click(self, interactor, event):
        """Pick nearest atom on left-click and highlight it."""
        interactor.GetInteractorStyle().OnLeftButtonDown()
        x, y     = interactor.GetEventPosition()
        renderer = self.plotter.renderer
        picker   = vtk.vtkCellPicker()
        picker.SetTolerance(0.005)
        picker.Pick(x, y, 0, renderer)
        if picker.GetCellId() != -1:
            pos = np.array(picker.GetPickPosition())
        else:
            coord = vtk.vtkCoordinate()
            coord.SetCoordinateSystemToDisplay()
            coord.SetValue(float(x), float(y), 0.5)
            pos = np.array(coord.GetComputedWorldValue(renderer))
        cube  = self.cubes[self.current_cube_index]
        dists = np.linalg.norm(cube['coordinates'] - pos, axis=1)
        idx   = int(np.argmin(dists))
        if idx in self.selected_atoms:
            self.selected_atoms.remove(idx)
        else:
            if len(self.selected_atoms) >= self.MAX_SELECTION:
                self.selected_atoms.pop(0)
            self.selected_atoms.append(idx)
        self._update_selected_highlights()
        self._update_selection_label()
        self.plotter.render()

    def _update_selected_highlights(self):
        for a in self.selected_atom_highlights:
            self.plotter.remove_actor(a)
        self.selected_atom_highlights = []
        cube = self.cubes[self.current_cube_index]
        b2a  = 0.529177 if cube['unit_bohr'] else 1.0
        for i, idx in enumerate(self.selected_atoms):
            e    = self.ELEMENT_DATA.get(cube['atoms'][idx])
            bs_r = (e[3] if e else 0.22) / b2a * self.atom_scale
            pos  = cube['coordinates'][idx]
            sph  = pv.Sphere(radius=bs_r * 1.45, center=pos,
                             theta_resolution=ATOM_SPHERE_RESOLUTION,
                             phi_resolution=ATOM_SPHERE_RESOLUTION)
            col  = ['yellow', 'orange', 'cyan', 'magenta'][i]
            a    = self.plotter.add_mesh(sph, color=col, opacity=0.55,
                                         smooth_shading=True,
                                         **self.render_style.material('highlight').kwargs())
            self.selected_atom_highlights.append(a)

    def _update_selection_label(self):
        """Update the plain-text label showing which atoms are selected."""
        if not self.selection_label:
            return
        cube = self.cubes[self.current_cube_index]
        if not self.selected_atoms:
            self.selection_label.setText("No atoms selected.")
        else:
            lines = []
            for i, idx in enumerate(self.selected_atoms):
                e   = self.ELEMENT_DATA.get(cube['atoms'][idx], ('?',))
                pos = cube['coordinates'][idx]
                lines.append(f"[{i+1}] {e[0]}{idx+1}  ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
            self.selection_label.setText("\n".join(lines))

        # The dropdown panel's height is only auto-fit to its content once,
        # at construction time (when this label still said "No atoms
        # selected.") -- re-fit it now so a longer, multi-atom selection
        # isn't clipped inside the panel's original (shorter) size.
        panel = self._dropdowns.get('measure', {}).get('panel') if hasattr(self, '_dropdowns') else None
        if panel is not None:
            panel.adjustSize()

    def compute_measurement(self):
        """Called by the Measure button."""
        cube   = self.cubes[self.current_cube_index]
        sel    = self.selected_atoms
        n      = len(sel)
        coords = [cube['coordinates'][i] for i in sel]

        def sym(idx):
            e = self.ELEMENT_DATA.get(cube['atoms'][idx], ('?',))
            return f"{e[0]}{idx+1}"

        if n < 2:
            self.measurement_label.setText("Select 2-4 atoms first.")
            return
        elif n == 2:
            d      = self._bond_length(coords[0], coords[1])
            d_ang  = d * (0.529177 if cube['unit_bohr'] else 1.0)
            result = f"Bond length\n{sym(sel[0])} — {sym(sel[1])}\n= {d_ang:.4f} Ang"
        elif n == 3:
            angle  = self._bond_angle(coords[0], coords[1], coords[2])
            result = f"Bond angle\n{sym(sel[0])}-{sym(sel[1])}-{sym(sel[2])}\n= {angle:.3f} deg"
        else:
            dih    = self._dihedral_angle(coords[0], coords[1], coords[2], coords[3])
            result = (f"Dihedral angle\n{sym(sel[0])}-{sym(sel[1])}-"
                      f"{sym(sel[2])}-{sym(sel[3])}\n= {dih:.3f} deg")
        self.measurement_label.setText(result)
        self._draw_measurement_annotation()

    def clear_selection(self):
        """Clear all selected atoms and reset labels."""
        for a in self.selected_atom_highlights:
            self.plotter.remove_actor(a)
        self.selected_atom_highlights = []
        self.selected_atoms = []
        if self.selection_label:
            self.selection_label.setText("No atoms selected.")
        if self.measurement_label:
            self.measurement_label.setText("")
        self._clear_measurement_actors()
        self.plotter.render()

    # ── Viewport measurement annotations ──────────────────────────────────────

    def _clear_measurement_actors(self):
        for a in self.measurement_actors:
            self.plotter.renderer.RemoveActor(a)
        self.measurement_actors = []

    def _draw_measurement_annotation(self):
        """Draw dashed lines and a floating text label in the 3D viewport."""
        self._clear_measurement_actors()
        cube   = self.cubes[self.current_cube_index]
        sel    = self.selected_atoms
        n      = len(sel)
        if n < 2:
            return
        coords = [cube['coordinates'][i] for i in sel]
        b2a    = 0.529177 if cube['unit_bohr'] else 1.0

        def sym(idx):
            e = self.ELEMENT_DATA.get(cube['atoms'][idx], ('?',))
            return f"{e[0]}{idx+1}"

        ann_color = (1.0, 1.0, 0.2) if self.background_color == 'black' else (0.1, 0.1, 0.7)

        # Draw dashed lines connecting selected atoms
        for k in range(n - 1):
            p1, p2 = np.array(coords[k]), np.array(coords[k+1])
            # Subdivide into segments for dashed appearance
            n_seg = 12
            for s in range(n_seg):
                if s % 2 == 0:
                    t1 = s / n_seg
                    t2 = (s + 1) / n_seg
                    seg = pv.Line(p1 + (p2-p1)*t1, p1 + (p2-p1)*t2)
                    a = self.plotter.add_mesh(seg, color=ann_color,
                                              line_width=2, style='wireframe')
                    self.measurement_actors.append(a)

        # Compute measurement text
        if n == 2:
            d = self._bond_length(coords[0], coords[1]) * (b2a if cube['unit_bohr'] else 1.0)
            text = f"{d:.3f} Ang"
            mid  = (np.array(coords[0]) + np.array(coords[1])) / 2
        elif n == 3:
            angle = self._bond_angle(coords[0], coords[1], coords[2])
            text  = f"{angle:.2f} deg"
            mid   = np.array(coords[1])   # place at vertex atom
        else:
            dih  = self._dihedral_angle(coords[0], coords[1], coords[2], coords[3])
            text = f"{dih:.2f} deg"
            mid  = (np.array(coords[1]) + np.array(coords[2])) / 2

        # Billboard text label at midpoint
        actor = vtk.vtkBillboardTextActor3D()
        actor.SetInput(text)
        actor.SetPosition(*mid)
        actor.SetDisplayOffset(0, 14)
        tp = actor.GetTextProperty()
        tp.SetFontFamilyToArial()
        tp.SetFontSize(14)
        tp.SetBold(True)
        tp.SetColor(*ann_color)
        tp.SetShadow(True)
        tp.SetShadowOffset(1, -1)
        tp.SetJustificationToCentered()
        tp.SetVerticalJustificationToBottom()
        self.plotter.renderer.AddActor(actor)
        self.measurement_actors.append(actor)
        self.plotter.render()

    # ── Measure panel ─────────────────────────────────────────────────────────

    def _build_measure_content(self, parent):
        lay = QVBoxLayout(parent); lay.setContentsMargins(14,12,14,14); lay.setSpacing(10)
        lay.addWidget(QLabel("<b>Click atoms in the viewport to select:</b>"))
        self.selection_label = QLabel("No atoms selected.")
        self.selection_label.setWordWrap(True)
        self.selection_label.setStyleSheet(
            "background:#fff;color:#111;border:1px solid #aaa;padding:4px;min-height:96px;")
        lay.addWidget(self.selection_label)
        br = QHBoxLayout()
        mb = QPushButton("Measure"); mb.clicked.connect(self.compute_measurement)
        cb = QPushButton("Clear");   cb.clicked.connect(self.clear_selection)
        br.addWidget(mb); br.addWidget(cb); lay.addLayout(br)
        self.measurement_label = QLabel("")
        self.measurement_label.setWordWrap(True)
        self.measurement_label.setStyleSheet(
            "background:#eef6ff;color:#00008B;border:1px solid #aac;"
            "padding:6px;font-weight:bold;min-height:44px;")
        lay.addWidget(self.measurement_label)
