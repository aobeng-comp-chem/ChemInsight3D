"""
Grid analysis tools of the Analysis panel.

AnalysisMixin is one part of MultiCubeVisualizer (ChemInsight3D.py),
which inherits it; its methods use the viewer's state through self.
"""
import numpy as np
import pyvista as pv
import os
from path_utils import default_dir as _default_dir, remember_dir as _remember_dir
from analysis import isosurface_fraction as isosurface_fraction
import grid_utils
from analysis import nci as nci
from PyQt5.QtWidgets import (
    QApplication, QVBoxLayout, QHBoxLayout, QComboBox, QCheckBox, QPushButton,
    QLabel, QLineEdit, QFileDialog, QMessageBox, QGroupBox, QDialog,
    QDialogButtonBox, QDoubleSpinBox, QGridLayout
)
from PyQt5.QtCore import Qt
from dialogs.analysis import ContourViewerDialog, RadialDensityDialog


class AnalysisMixin:
    """
    Surfaces coloured by another cube, NCI, difference density, cube
    arithmetic, and the analysis dialogs.
    """

    # ── Surfaces coloured by another cube ─────────────────────────────────────
    #
    # cube['surface_map'] = {'source': id of the colouring cube, 'cmap',
    # 'clim': (lo, hi) or None for symmetric auto, 'title'}.

    SURFACE_MAP_CMAPS = [
        ("Blue–green–red (NCI)", "jet"),
        ("Red–white–blue (ESP)", "RdBu"),
        ("Cool–warm", "coolwarm"),
        ("Viridis", "viridis"),
    ]

    def _surface_map(self, index=None):
        """(source record, settings) colouring cube index (default current), or None."""
        if not self.cubes:
            return None
        index = self.current_cube_index if index is None else index
        settings = self.cubes[index].get('surface_map')
        if not settings:
            return None
        for rec in self.cubes:
            if rec.get('id') == settings.get('source') and rec is not self.cubes[index]:
                return rec, settings
        return None

    def _sample_surface_map(self, mesh, source):
        """mesh with point array 'map': the source cube's values interpolated onto it."""
        if mesh is None or mesh.n_points == 0:
            return mesh
        cube = self.cubes[self.current_cube_index]
        factor = 1.0
        if cube['unit_bohr'] != source['unit_bohr']:                 # put both in the shown cube's units
            factor = 1 / 0.529177 if cube['unit_bohr'] else 0.529177
        img = pv.ImageData(dimensions=source['dimensions'],
                           spacing=tuple(np.asarray(source['spacing'], dtype=float) * factor),
                           origin=tuple(np.asarray(source['origin'], dtype=float) * factor))
        img.point_data['map'] = np.asarray(source['data']).ravel(order='F')
        sampled = mesh.sample(img)
        out = mesh.copy()
        out.point_data['map'] = np.asarray(sampled.point_data['map'])
        return out

    @staticmethod
    def _auto_clim(mesh):
        values = np.asarray(mesh.point_data['map']) if mesh.n_points else np.zeros(1)
        top = float(np.max(np.abs(values))) or 1.0
        return (-top, top)

    def _add_mapped_surface(self, mesh, settings):
        if mesh is None or mesh.n_points == 0:
            return None
        clim = settings.get('clim') or self._auto_clim(mesh)
        fg = self._label_color()
        return self.plotter.add_mesh(
            mesh, scalars='map', cmap=settings.get('cmap', 'jet'), clim=list(clim),
            opacity=self.surface_opacity, style='surface', smooth_shading=True,
            **self.render_style.material('lobe').kwargs(),
            show_scalar_bar=True,
            scalar_bar_args=dict(title=settings.get('title') or 'value', color=fg,
                                 vertical=True, position_x=0.88, position_y=0.25,
                                 height=0.5, width=0.06, fmt="%.3f",
                                 title_font_size=12, label_font_size=11))

    def _remove_surface_map_bar(self):
        if self.plotter is None:
            return
        for title in list(getattr(self.plotter, 'scalar_bars', {}).keys()):
            self.plotter.remove_scalar_bar(title, render=False)

    def set_surface_map(self, index, source_index, cmap="jet", clim=None, title=None):
        """Colour cube index's surface by cube source_index (None: plain lobes again)."""
        cube = self.cubes[index]
        if source_index is None:
            cube.pop('surface_map', None)
        else:
            source = self.cubes[source_index]
            cube['surface_map'] = {
                'source': source['id'], 'cmap': cmap,
                'clim': None if clim is None else [float(clim[0]), float(clim[1])],
                'title': title or (source.get('label') or os.path.basename(self.cube_files[source_index])),
            }
        if index == self.current_cube_index and self.plotter is not None:
            self.update_visualization()

    def show_surface_map_dialog(self):
        if len(self.cubes) < 2:
            QMessageBox.information(self.main_window, "Colour Surface",
                                    "Load a second cube to colour this one's surface by.")
            return
        cur = self.current_cube_index
        settings = self.cubes[cur].get('surface_map') or {}
        dlg = QDialog(self.main_window)
        dlg.setWindowTitle("Colour Surface by Cube")
        lay = QGridLayout(dlg)
        lay.addWidget(QLabel(f"Surface of: {os.path.basename(self.cube_files[cur])}"), 0, 0, 1, 3)
        lay.addWidget(QLabel("Colour by:"), 1, 0)
        src_combo = QComboBox()
        src_combo.addItem("Nothing (plain lobes)", None)
        for i, f in enumerate(self.cube_files):
            if i != cur:
                src_combo.addItem(os.path.basename(f), i)
                if self.cubes[i].get('id') == settings.get('source'):
                    src_combo.setCurrentIndex(src_combo.count() - 1)
        lay.addWidget(src_combo, 1, 1, 1, 2)
        lay.addWidget(QLabel("Colours:"), 2, 0)
        cmap_combo = QComboBox()
        for label, name in self.SURFACE_MAP_CMAPS:
            cmap_combo.addItem(label, name)
        cmap_combo.setCurrentIndex(max(0, cmap_combo.findData(settings.get('cmap', 'jet'))))
        lay.addWidget(cmap_combo, 2, 1, 1, 2)
        auto_check = QCheckBox("Automatic range (symmetric)")
        auto_check.setChecked(settings.get('clim') is None)
        lay.addWidget(auto_check, 3, 0, 1, 3)
        lo_spin, hi_spin = QDoubleSpinBox(), QDoubleSpinBox()
        for spin, val in ((lo_spin, (settings.get('clim') or [-0.05, 0.05])[0]),
                          (hi_spin, (settings.get('clim') or [-0.05, 0.05])[1])):
            spin.setRange(-1e6, 1e6); spin.setDecimals(4); spin.setSingleStep(0.005)
            spin.setValue(val)
        lay.addWidget(QLabel("From / to:"), 4, 0)
        lay.addWidget(lo_spin, 4, 1)
        lay.addWidget(hi_spin, 4, 2)

        def sync():
            for w in (lo_spin, hi_spin):
                w.setEnabled(not auto_check.isChecked())
        auto_check.toggled.connect(sync)
        sync()
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns, 5, 0, 1, 3)
        if dlg.exec_() != QDialog.Accepted:
            return
        clim = None if auto_check.isChecked() else (lo_spin.value(), hi_spin.value())
        self.set_surface_map(cur, src_combo.currentData(), cmap_combo.currentData(), clim,
                             settings.get('title') if src_combo.currentData() is not None
                             and self.cubes[src_combo.currentData()].get('id') == settings.get('source')
                             else None)

    # ── NCI analysis ──────────────────────────────────────────────────────────

    def compute_nci_cubes(self, index=None):
        """
        Add the reduced density gradient and sign(lambda_2) rho cubes of
        density cube index (default current) to the list, with the gradient
        cube pinned at isovalue 0.5 and coloured by the other. Returns the
        new indices (rdg, signed).
        """
        index = self.current_cube_index if index is None else index
        cube = self.cubes[index]
        rho = np.asarray(cube['data'], dtype=float)
        spacing = nci.spacing_in_bohr(cube['spacing'], cube['unit_bohr'])
        s, signed = nci.nci_grids(rho, spacing)
        base = os.path.splitext(os.path.basename(self.cube_files[index]))[0]
        meta = {k: cube[k] for k in ('origin', 'spacing', 'dimensions', 'atoms',
                                     'coordinates', 'bonds', 'unit_bohr')}
        i_rdg = self._append_cube_to_list(f"{base}_NCI_RDG", dict(meta, data=s),
                                          marker="  ●", color="#a6e3a1", unsaved=True)
        i_sgn = self._append_cube_to_list(f"{base}_NCI_SIGN_L2_RHO", dict(meta, data=signed),
                                          marker="  ●", color="#a6e3a1", unsaved=True)
        self.cubes[i_rdg]['isovalue'] = nci.DEFAULT_S_ISOVALUE
        self.set_surface_map(i_rdg, i_sgn, cmap="jet", clim=nci.DEFAULT_COLOR_RANGE,
                             title="sign(l2)*rho (au)")       # VTK's font has no Greek
        return i_rdg, i_sgn

    def run_nci_analysis(self):
        if not self.cubes:
            QMessageBox.information(self.main_window, "NCI Analysis",
                                    "Load or compute a total electron density cube first "
                                    "(Density… in the orbital picker).")
            return
        cube = self.cubes[self.current_cube_index]
        name = os.path.basename(self.cube_files[self.current_cube_index])
        if isosurface_fraction.guess_weight(cube['data_min'], cube['data_max'], name) != 'density':
            answer = QMessageBox.question(
                self.main_window, "NCI Analysis",
                f"{name} has negative values, so it does not look like an electron density.\n"
                "NCI needs the total density. Continue anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            i_rdg, _ = self.compute_nci_cubes()
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self.main_window, "NCI Analysis", f"NCI analysis failed:\n{e}")
            return
        QApplication.restoreOverrideCursor()
        self._select_cube(i_rdg)

    # ── Difference density ────────────────────────────────────────────────────

    def open_diff_density_dialog(self):
        """Quick preset: ρ(A) − ρ(B) with diverging colormap annotation."""
        if len(self.cubes) < 2:
            QMessageBox.information(self.main_window, "Difference Density",
                "Load at least 2 cube files first.\n"
                "Typically: cube A = excited/product density, cube B = ground/reactant.")
            return
        dlg = QDialog(self.main_window)
        dlg.setWindowTitle("Electron Density Difference Map")
        dlg.setMinimumWidth(380)
        lay = QVBoxLayout(dlg)
        names = [os.path.basename(f) for f in self.cube_files]
        g = QGroupBox("ρ(A) − ρ(B)")
        gl = QGridLayout(g)
        gl.addWidget(QLabel("Density A (e.g. excited state):"), 0, 0)
        ca_combo = QComboBox(); [ca_combo.addItem(n) for n in names]
        gl.addWidget(ca_combo, 0, 1)
        gl.addWidget(QLabel("Density B (e.g. ground state):"), 1, 0)
        cb_combo = QComboBox(); [cb_combo.addItem(n) for n in names]
        if len(names) > 1: cb_combo.setCurrentIndex(1)
        gl.addWidget(cb_combo, 1, 1)
        lay.addWidget(g)
        out_row = QHBoxLayout()
        out_edit = QLineEdit("diff_density.cube")
        out_row.addWidget(QLabel("Output:")); out_row.addWidget(out_edit)
        load_chk = QCheckBox("Load result"); load_chk.setChecked(True)
        out_row.addWidget(load_chk)
        lay.addLayout(out_row)
        info = QLabel(
            "The result will be visualized with the\n"
            "current color scheme: positive lobe =\n"
            "charge gain, negative lobe = charge loss."
        )
        info.setStyleSheet("color: #a6adc8; font-size: 9pt;")
        lay.addWidget(info)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("Compute")
        lay.addWidget(btns)
        btns.rejected.connect(dlg.reject)
        def compute():
            ca = self.cubes[ca_combo.currentIndex()]
            cb = self.cubes[cb_combo.currentIndex()]
            mismatch = grid_utils.grid_mismatch(ca, cb)
            if mismatch:
                QMessageBox.warning(dlg, "Grid mismatch",
                    f"Densities A and B must be on the same grid.\n{mismatch}")
                return
            result = dict(
                origin=ca['origin'], spacing=ca['spacing'],
                dimensions=ca['dimensions'],
                atoms=ca['atoms'].copy(), coordinates=ca['coordinates'].copy(),
                data=ca['data'] - cb['data'],
                bonds=ca['bonds'], unit_bohr=ca['unit_bohr'],
                iso_weight='density',
            )
            path = out_edit.text().strip() or "diff_density.cube"
            if not path.endswith('.cube'): path += '.cube'
            try:
                self._write_cube(result, path, "Difference density: rho(A)-rho(B)")
            except Exception as e:
                QMessageBox.critical(dlg, "Write error", str(e)); return
            dlg.accept()
            if load_chk.isChecked():
                # Append result to existing list — keep input cubes visible
                idx = self._append_cube_to_list(path, result)
                self.clear_selection()
                if self.cube_list is not None:
                    self.cube_list.setCurrentRow(idx)
                else:
                    self.switch_cube(idx)
            else:
                QMessageBox.information(self.main_window, "Done",
                                        f"Saved to:\n{path}")
        btns.accepted.connect(compute)
        dlg.exec_()

    # ── Cube operations ───────────────────────────────────────────────────────

    @staticmethod
    def _apply_cube_operation(op, cube_a, cube_b, scalar):
        """
        Evaluate one cube-algebra expression.

        Division guards against a near-zero denominator by returning 0 there,
        rather than propagating inf/nan into the grid.  Raises ValueError when
        a two-cube operation is given grids that do not cover the same points
        (different dimensions, origin or spacing).
        """
        if "scalar" in op:
            return cube_a['data'] * scalar
        mismatch = grid_utils.grid_mismatch(cube_a, cube_b)
        if mismatch:
            raise ValueError(f"Cubes A and B are not on the same grid.\n{mismatch}")
        if op == "A + B":
            return cube_a['data'] + cube_b['data']
        if op == "A \u2212 B":
            return cube_a['data'] - cube_b['data']
        if op == "A \u00d7 B":
            return cube_a['data'] * cube_b['data']
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(np.abs(cube_b['data']) > 1e-30,
                            cube_a['data'] / cube_b['data'], 0.0)

    @staticmethod
    def _cube_like(base_cube, data):
        """A new cube sharing *base_cube*'s geometry but carrying *data*."""
        return dict(origin=base_cube['origin'], spacing=base_cube['spacing'],
                    dimensions=base_cube['dimensions'],
                    atoms=base_cube['atoms'].copy(),
                    coordinates=base_cube['coordinates'].copy(),
                    data=data, bonds=base_cube['bonds'],
                    unit_bohr=base_cube['unit_bohr'])

    def _build_cube_operations_dialog(self):
        """The cube-algebra dialog.  Returns (dlg, read_options, button_box)."""
        dlg = QDialog(self.main_window)
        dlg.setWindowTitle("Cube Operations")
        dlg.setMinimumWidth(420)
        layout = QVBoxLayout(dlg)
        names = [os.path.basename(f) for f in self.cube_files]

        op_box = QGroupBox("Operation")
        op_grid = QGridLayout(op_box)
        op_combo = QComboBox()
        op_combo.addItems(["A + B", "A \u2212 B", "A \u00d7 B", "A \u00f7 B",
                           "A \u00d7 scalar"])
        op_grid.addWidget(QLabel("Operation:"), 0, 0)
        op_grid.addWidget(op_combo, 0, 1, 1, 2)
        op_grid.addWidget(QLabel("Cube A:"), 1, 0)
        a_combo = QComboBox()
        for n in names:
            a_combo.addItem(n)
        op_grid.addWidget(a_combo, 1, 1, 1, 2)

        b_label = QLabel("Cube B:")
        b_combo = QComboBox()
        for n in names:
            b_combo.addItem(n)
        if len(names) > 1:
            b_combo.setCurrentIndex(1)
        op_grid.addWidget(b_label, 2, 0)
        op_grid.addWidget(b_combo, 2, 1, 1, 2)

        scalar_label = QLabel("Scalar value:")
        scalar_spin = QDoubleSpinBox()
        scalar_spin.setRange(-1e9, 1e9)
        scalar_spin.setDecimals(6)
        scalar_spin.setValue(1.0)
        scalar_spin.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
        op_grid.addWidget(scalar_label, 3, 0)
        op_grid.addWidget(scalar_spin, 3, 1)

        def on_op_changed(text):
            is_scalar = "scalar" in text
            b_label.setVisible(not is_scalar)
            b_combo.setVisible(not is_scalar)
            scalar_label.setVisible(is_scalar)
            scalar_spin.setVisible(is_scalar)

        op_combo.currentTextChanged.connect(on_op_changed)
        on_op_changed(op_combo.currentText())
        layout.addWidget(op_box)

        out_box = QGroupBox("Output")
        out_layout = QHBoxLayout(out_box)
        out_edit = QLineEdit("result.cube")
        out_btn = QPushButton("Browse…")

        def browse_out():
            _qd = QFileDialog(dlg, "Save result cube")
            _qd.setOption(QFileDialog.DontUseNativeDialog)
            _qd.setDirectory(_default_dir())
            _qd.setAcceptMode(QFileDialog.AcceptSave)
            _qd.setFileMode(QFileDialog.AnyFile)
            _qd.selectFile(out_edit.text())
            _qd.setNameFilter("Cube Files (*.cube)")
            path = _qd.selectedFiles()[0] if _qd.exec_() else ""
            _remember_dir(path)
            if path:
                out_edit.setText(path)

        out_btn.clicked.connect(browse_out)
        load_check = QCheckBox("Load result into viewer")
        load_check.setChecked(True)
        out_layout.addWidget(out_edit)
        out_layout.addWidget(out_btn)
        out_layout.addWidget(load_check)
        layout.addWidget(out_box)

        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.button(QDialogButtonBox.Ok).setText("Compute")
        layout.addWidget(btn_box)

        def read_options():
            out_path = out_edit.text().strip() or "result.cube"
            if not out_path.lower().endswith('.cube'):
                out_path += '.cube'
            return {
                "op": op_combo.currentText(),
                "cube_a": self.cubes[a_combo.currentIndex()],
                "cube_b": self.cubes[b_combo.currentIndex()],
                "scalar": scalar_spin.value(),
                "out_path": out_path,
                "load": load_check.isChecked(),
            }

        return dlg, read_options, btn_box

    def open_cube_operations_dialog(self):
        """Show the cube operations dialog."""
        if len(self.cubes) < 1:
            QMessageBox.information(self.main_window, "Cube Operations",
                                    "Load at least one cube file first.")
            return

        dlg, read_options, btn_box = self._build_cube_operations_dialog()
        btn_box.rejected.connect(dlg.reject)

        def compute():
            opts = read_options()
            try:
                result_data = self._apply_cube_operation(
                    opts["op"], opts["cube_a"], opts["cube_b"], opts["scalar"])
            except ValueError as e:
                QMessageBox.warning(dlg, "Grid mismatch", str(e))
                return

            result_cube = self._cube_like(opts["cube_a"], result_data)
            out_path = opts["out_path"]
            try:
                self._write_cube(result_cube, out_path,
                                 comment=f"CubeVisualizer: {opts['op']}")
            except Exception as e:
                QMessageBox.critical(dlg, "Write error", str(e))
                return

            dlg.accept()
            if opts["load"]:
                idx = self._append_cube_to_list(out_path, result_cube)
                self.clear_selection()
                self._select_cube(idx)
            else:
                QMessageBox.information(self.main_window, "Done",
                                        f"Result saved to:\n{out_path}")

        btn_box.accepted.connect(compute)
        dlg.exec_()

    # ── Analysis dialogs and panel ────────────────────────────────────────────

    def open_contour_viewer(self):
        """Open (or raise) the non-modal 2D contour slice viewer."""
        if not self.cubes:
            QMessageBox.information(
                self.main_window, "2D Contour Viewer",
                "Load at least one cube file first.")
            return
        dlg = self._panels.get('contour')
        if dlg is None or not dlg.isVisible():
            dlg = ContourViewerDialog(self, self.main_window)
            dlg.setWindowModality(Qt.NonModal)
            self._panels['contour'] = dlg
            dlg.show()
        else:
            dlg._populate_cube_combo()
            dlg._redraw()
            dlg.raise_()
            dlg.activateWindow()

    def open_radial_density_dialog(self):
        """Open (or raise) the non-modal radial density profile viewer."""
        if not self.cubes:
            QMessageBox.information(
                self.main_window, "Radial Density Profile",
                "Load at least one cube file first.")
            return
        dlg = self._panels.get('radial')
        if dlg is None or not dlg.isVisible():
            dlg = RadialDensityDialog(self, self.main_window)
            dlg.setWindowModality(Qt.NonModal)
            self._panels['radial'] = dlg
            dlg.show()
        else:
            dlg._populate_cube_combo()
            dlg._redraw()
            dlg.raise_()
            dlg.activateWindow()

    def open_scientific_analysis(self, tab=0):
        from dialogs.scientific import ScientificAnalysisDialog
        dialog = getattr(self, '_scientific_analysis_dialog', None)
        if dialog is None:
            dialog = ScientificAnalysisDialog(self, tab)
            self._scientific_analysis_dialog = dialog
        else:
            dialog.refresh_inputs()
            dialog.tabs.setCurrentIndex(tab)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    # Analysis menu entries that are hidden for now. Their code is kept; remove
    # a label from this set to show its button again.
    HIDDEN_ANALYSIS_ACTIONS = frozenset({
        "Fragments / Projected DOS...",
        "Atomic Charges / Spin...",
        "Quantitative Density Analysis...",
        "Orbital Matching...",
        "NCI Scatter Plot...",
        "Bond / Spherical Profiles...",
        "NCI Analysis…",
    })

    def _build_analysis_content(self, parent):
        lay = QVBoxLayout(parent); lay.setContentsMargins(14,12,14,14); lay.setSpacing(10)
        for lbl, tip, fn in [
            ("Fragments / Projected DOS...", "Atom-group character of orbitals", lambda: self.open_scientific_analysis(0)),
            ("Atomic Charges / Spin...", "Full-density Mulliken, Lowdin and NAO populations", lambda: self.open_scientific_analysis(1)),
            ("Quantitative Density Analysis...", "Redistribution integrals and grid completeness", lambda: self.open_scientific_analysis(2)),
            ("Orbital Matching...", "AO or grid overlaps without changing basis order", lambda: self.open_scientific_analysis(3)),
            ("NCI Scatter Plot...", "Select interaction regions in a scatter plot and in 3D", lambda: self.open_scientific_analysis(4)),
            ("Bond / Spherical Profiles...", "Atom-to-atom lines and spherical averages", lambda: self.open_scientific_analysis(5)),
            ("Difference Density Map…",  "rho(A)-rho(B)",              self.open_diff_density_dialog),
            ("Cube Operations…",         "Add/subtract/scale cubes",    self.open_cube_operations_dialog),
            ("2D Contour Viewer…",       "Slice viewer with iso-contours", self.open_contour_viewer),
            ("Radial Density Profile…",  "psi^2*r^2 along axis through atom", self.open_radial_density_dialog),
            ("NCI Analysis…",            "Non-covalent interactions from the shown density cube",
             self.run_nci_analysis),
        ]:
            btn = QPushButton(lbl); btn.setToolTip(tip)
            btn.setMinimumHeight(32)
            btn.setStyleSheet("text-align:left;padding-left:8px;")
            self._connect_dropdown_action(btn, fn); lay.addWidget(btn)
            btn.setVisible(lbl not in self.HIDDEN_ANALYSIS_ACTIONS)
