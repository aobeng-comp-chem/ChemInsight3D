"""Original Qt workflows for the six quantitative analysis tools."""
import csv
import os
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (QDialog, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
    QLabel, QPushButton, QComboBox, QLineEdit, QPlainTextEdit, QDoubleSpinBox,
    QSpinBox, QCheckBox, QFileDialog, QMessageBox, QTableWidget, QTableWidgetItem,
    QAbstractItemView, QSplitter)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.widgets import RectangleSelector
from matplotlib import colormaps
from elements import ELEMENT_DATA
from analysis import quantitative as sa
from path_utils import default_dir, remember_dir


class AnalysisWorker(QThread):
    ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, calculation, parent):
        super().__init__(parent)
        self.calculation = calculation

    def run(self):
        try:
            self.ready.emit(self.calculation())
        except Exception as exc:
            self.error.emit(str(exc))


def _double(low, high, value, decimals=3):
    w = QDoubleSpinBox()
    w.setRange(low, high); w.setDecimals(decimals); w.setValue(value)
    return w


def _combo(items):
    w = QComboBox(); w.addItems(items)
    return w


def _row(layout, *widgets):
    line = QHBoxLayout()
    for widget in widgets:
        line.addWidget(QLabel(widget) if isinstance(widget, str) else widget)
    layout.addLayout(line)
    return line


def _symbol(z):
    return ELEMENT_DATA.get(int(z), (f"Z{z}",))[0]


def _display(value):
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{value:.7g}" if np.isfinite(value) else ""
    return str(value)


def _source_of(details):
    for key in ("basis_source_path", "source_path"):
        path = (details or {}).get(key)
        if path and os.path.isfile(path) and os.path.splitext(path)[1].lower() in (".47", ".31", ".fchk", ".fck", ".molden"):
            return path
    return None


class AnalysisPage(QWidget):
    def __init__(self, title, parent):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        self.controls = QVBoxLayout(); self.layout.addLayout(self.controls)
        self.summary = QLabel(); self.summary.setWordWrap(True); self.layout.addWidget(self.summary)
        self.figure = Figure(figsize=(7, 4), constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(400, 220)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSortingEnabled(False)
        split = QSplitter(Qt.Vertical)
        chart = QWidget(); lay = QVBoxLayout(chart); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self)); lay.addWidget(self.canvas)
        split.addWidget(chart); split.addWidget(self.table); split.setSizes([320, 180])
        self.layout.addWidget(split)
        csv_btn, image_btn = QPushButton("Export table CSV..."), QPushButton("Save plot...")
        _row(self.layout, csv_btn, image_btn)
        csv_btn.clicked.connect(self.export_csv); image_btn.clicked.connect(self.export_plot)
        self.title, self.headers, self.rows = title, [], []

    def show_table(self, headers, rows):
        self.headers, self.rows = headers, list(rows)
        self.table.clear(); self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers); self.table.setRowCount(min(1500, len(self.rows)))
        for i, row in enumerate(self.rows[:1500]):
            for j, value in enumerate(row):
                self.table.setItem(i, j, QTableWidgetItem(_display(value)))
        self.table.resizeColumnsToContents()
        self.table.setToolTip(f"Showing up to 1500 of {len(self.rows)} rows. CSV exports all rows.")

    def export_csv(self):
        if not self.headers:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export analysis", os.path.join(default_dir(), "analysis.csv"), "CSV (*.csv)")
        if not path:
            return
        remember_dir(path)
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f); writer.writerow(self.headers); writer.writerows(self.rows)
        except OSError as exc:
            QMessageBox.warning(self, "Export error", str(exc))

    def export_plot(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save analysis plot", os.path.join(default_dir(), "analysis.png"), "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if not path:
            return
        remember_dir(path)
        original = self.figure.get_size_inches().copy()
        try:
            self.figure.set_size_inches(9, 6, forward=False)
            self.figure.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
        except Exception as exc:
            QMessageBox.warning(self, "Export error", str(exc))
        finally:
            self.figure.set_size_inches(original, forward=False)
            self.canvas.draw_idle()


class ScientificAnalysisDialog(QDialog):
    TAB_NAMES = ("Fragments / PDOS", "Charges / spin", "Density difference", "Orbital matching", "NCI scatter", "Bond / radial profiles")

    def __init__(self, viewer, tab=0):
        super().__init__(viewer.main_window)
        self.viewer = viewer
        self.setWindowTitle("Scientific Analysis - ChemInsight3D"); self.resize(1100, 900)
        self._worker = None; self._buttons = []; self._cube_combos = []; self._group_combos = []
        self._fragment_result = self._charge_result = self._nci_result = None
        self._selector = None
        layout = QVBoxLayout(self)
        self.source = QLineEdit(viewer._bond_order_source() or "")
        browse, refresh = QPushButton("Browse source..."), QPushButton("Refresh loaded cubes")
        _row(layout, "Wavefunction:", self.source, browse, refresh)
        browse.clicked.connect(lambda: self._browse(self.source)); refresh.clicked.connect(self.refresh_inputs)
        self.spin = _combo(["alpha", "beta"]); self.method = _combo(sa.POPULATION_METHODS); self.method.setCurrentText("Lowdin")
        _row(layout, "Spin (orbitals):", self.spin, "Population method:", self.method)
        self.fragments = QPlainTextEdit(getattr(viewer, "_analysis_fragment_text", ""))
        self.fragments.setPlaceholderText("Metal: 1\nLigand A: 2-3\nLigand B: 4-5\nUnassigned atoms form 'Other atoms'.")
        self.fragments.setMaximumHeight(80)
        _row(layout, "Fragments (atom numbers, disjoint):", self.fragments)
        self.fragments.textChanged.connect(self._remember_fragments)
        note = QLabel("Source / fragment controls apply to populations and AO matching. Cube analyses use their tab selectors. Field values are in atomic units.")
        note.setWordWrap(True); layout.addWidget(note)
        self.tabs = QTabWidget(); layout.addWidget(self.tabs)
        self.pages = []
        for title in self.TAB_NAMES:
            page = AnalysisPage(title, self); self.pages.append(page); self.tabs.addTab(page, title)
        self._build_fragments(); self._build_charges(); self._build_difference()
        self._build_matching(); self._build_nci(); self._build_profiles()
        self.status = QLabel("Ready"); self.status.setWordWrap(True); layout.addWidget(self.status)
        self.refresh_inputs(); self.tabs.setCurrentIndex(tab)

    def _remember_fragments(self):
        self.viewer._analysis_fragment_text = self.fragments.toPlainText()

    def _browse(self, line):
        path, _ = QFileDialog.getOpenFileName(self, "Select wavefunction", default_dir(), "Wavefunctions (*.fchk *.fck *.molden *.47 *.31);;All files (*)")
        if path:
            line.setText(path); remember_dir(path)

    def _button(self, page, label, action):
        button = QPushButton(label); page.controls.addWidget(button)
        button.clicked.connect(lambda: self._invoke(action)); self._buttons.append(button)
        return button

    def _invoke(self, action):
        try:
            action()
        except Exception as exc:
            self._error(str(exc))

    def _error(self, message):
        self.status.setText("Analysis failed: " + message)
        QMessageBox.warning(self, "Analysis", message)

    def _run(self, calculation, display):
        if self._worker is not None and self._worker.isRunning():
            return
        self.status.setText("Computing...")
        for button in self._buttons:
            button.setEnabled(False)
        worker = AnalysisWorker(calculation, self); self._worker = worker
        worker.ready.connect(lambda result: self._invoke(lambda: display(result)))
        worker.error.connect(self._error); worker.finished.connect(self._finished)
        worker.start()

    def _finished(self):
        for button in self._buttons:
            button.setEnabled(True)
        if self.status.text() == "Computing...":
            self.status.setText("Ready. Tables and plots can be exported.")
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.calculation = None
            worker.deleteLater()

    def closeEvent(self, event):
        if self._worker is not None and self._worker.isRunning():
            self.status.setText("Calculation is running; close this window after it finishes.")
            event.ignore(); return
        self.clear_highlights(); super().closeEvent(event)

    def _cube_combo(self):
        combo = QComboBox(); self._cube_combos.append(combo)
        return combo

    def _group_combo(self):
        combo = QComboBox(); self._group_combos.append(combo)
        return combo

    def refresh_inputs(self):
        for combo in self._cube_combos:
            chosen = combo.currentData(); combo.blockSignals(True); combo.clear()
            for i, cube in enumerate(self.viewer.cubes):
                combo.addItem(f"{i + 1}: {cube.get('label') or os.path.basename(self.viewer.cube_files[i])}", cube.get("id", i))
            combo.setCurrentIndex(max(0, combo.findData(chosen))); combo.blockSignals(False)
        for combo in self._group_combos:
            chosen = combo.currentData()
            combo.clear(); combo.addItem("Canonical source orbitals", None)
            for i, cube in enumerate(self.viewer.cubes):
                if (cube.get("source_details") or {}).get("orbitals"):
                    combo.addItem(f"Loaded group: {cube.get('label') or i + 1}", cube.get("id", i))
            combo.setCurrentIndex(max(0, combo.findData(chosen)))
        n = max((len(c["atoms"]) for c in self.viewer.cubes), default=1)
        self.profile_a.setRange(1, n); self.profile_b.setRange(1, n); self.profile_b.setValue(min(2, n))
        self.direction_a.setRange(1, n); self.direction_b.setRange(1, n); self.direction_b.setValue(min(2, n))

    def _record(self, combo):
        chosen = combo.currentData()
        for i, cube in enumerate(self.viewer.cubes):
            if cube.get("id", i) == chosen:
                return cube
        raise ValueError("Select a loaded cube; refresh inputs if the cube list has changed.")

    def _snapshot(self, combo):
        cube = self._record(combo)
        return dict(cube, data=cube["data"])

    def _kind(self, combo):
        rec = self._record(combo)
        index = next(i for i, c in enumerate(self.viewer.cubes) if c is rec)
        return self.viewer._iso_weight_for(index)

    def _require_kind(self, combo, kind):
        if self._kind(combo) != kind:
            raise ValueError(f"This analysis requires a {kind} grid. Check the cube and its 'Encloses as' setting.")

    def _group_details(self, combo):
        return None if combo.currentData() is None else self._record(combo).get("source_details")

    def _build_fragments(self):
        page = self.pages[0]
        self.fragment_group = self._group_combo(); self.fwhm = _double(0.01, 10, 0.4)
        _row(page.controls, "Orbitals:", self.fragment_group, "DOS FWHM (eV):", self.fwhm)
        self.dos_low, self.dos_high = _double(-100000, 100000, -30), _double(-100000, 100000, 20)
        _row(page.controls, "DOS energy window (eV):", self.dos_low, "to", self.dos_high)
        self._button(page, "Calculate fragment contributions and projected DOS", self.compute_fragments)
        self.filter_fragment = QComboBox(); self.filter_cutoff = _double(-1000, 100, 0, 1)
        _row(page.controls, "Filter fragment:", self.filter_fragment, "Minimum contribution (%):", self.filter_cutoff)
        self.filter_fragment.currentIndexChanged.connect(self._filter_fragments)
        self.filter_cutoff.valueChanged.connect(self._filter_fragments)
        page.table.itemSelectionChanged.connect(self._fragment_bar)

    def compute_fragments(self):
        path, spin, method = self.source.text().strip(), self.spin.currentText(), self.method.currentText()
        text, width, details = self.fragments.toPlainText(), self.fwhm.value(), self._group_details(self.fragment_group)
        energy_window = (self.dos_low.value(), self.dos_high.value())
        if details:
            path = _source_of(details) or path
            if details.get("spin", spin) != spin:
                raise ValueError("Choose the loaded group's spin before analysing it.")
        def calculate():
            wave = sa.load_wavefunction(path, spin)
            groups = sa.parse_fragments(text, len(wave.atom_info))
            if details:
                c, e, occ, ids = sa.orbitals_from_details(wave, details)
                return sa.fragment_analysis(wave, groups, method, c, e, occ, ids, width, energy_window)
            return sa.fragment_analysis(wave, groups, method, fwhm_ev=width, energy_window=energy_window)
        self._run(calculate, self._show_fragments)

    def _show_fragments(self, result):
        self._fragment_result = result
        self.filter_fragment.blockSignals(True); self.filter_fragment.clear()
        self.filter_fragment.addItem("All orbitals", -1)
        for i, name in enumerate(result["names"]):
            self.filter_fragment.addItem(name, i)
        self.filter_fragment.blockSignals(False)
        page = self.pages[0]; page.figure.clear()
        self.fragment_axes = page.figure.subplots(1, 2)
        axis = self.fragment_axes[1]
        if result["dos"] is not None:
            for name, dos in zip(result["names"], result["dos"]):
                axis.plot(result["dos_energy"], dos, label=name)
            axis.set_xlabel("Orbital energy (eV)"); axis.set_ylabel("Projected DOS (states/eV)"); axis.legend(fontsize=8)
        else:
            axis.text(.5, .5, "No physical orbital energies available\nPDOS is not computed", ha="center", va="center", transform=axis.transAxes)
        page.summary.setText(f"{result['method']} populations. Contributions sum to 100%; signed Mulliken values are retained. DOS weights count orbital character, not occupation-weighted electrons.")
        self._filter_fragments()

    def _filter_fragments(self, *_):
        result = self._fragment_result
        if result is None:
            return
        group = self.filter_fragment.currentData()
        mask = np.ones(len(result["indices"]), dtype=bool) if group is None or group < 0 else result["weights"][group] * 100 >= self.filter_cutoff.value()
        self.fragment_rows = np.flatnonzero(mask)
        ev = result["energies_ev"]; occ = result["occupations"]
        rows = [[result["indices"][i], None if ev is None else ev[i], None if occ is None else occ[i], *list(100 * result["weights"][:, i])] for i in self.fragment_rows]
        self.pages[0].show_table(["Orbital", "Energy (eV)", "Occupation", *[name + " (%)" for name in result["names"]]], rows)
        if rows:
            self.pages[0].table.selectRow(0)
        self._fragment_bar()

    def _fragment_bar(self):
        if self._fragment_result is None or not hasattr(self, "fragment_axes"):
            return
        axis = self.fragment_axes[0]; axis.clear()
        row = self.pages[0].table.currentRow()
        if 0 <= row < len(self.fragment_rows):
            i = self.fragment_rows[row]; result = self._fragment_result
            left_pos = left_neg = 0.0
            for name, weight in zip(result["names"], result["weights"][:, i] * 100):
                left = left_pos if weight >= 0 else left_neg
                axis.barh([0], [weight], left=[left], label=name)
                if weight >= 0:
                    left_pos += weight
                else:
                    left_neg += weight
            axis.set_title(f"Orbital {result['indices'][i]}"); axis.set_xlabel("Fragment contribution (%)")
            axis.set_yticks([]); axis.legend(fontsize=8)
        self.pages[0].canvas.draw_idle()

    def _build_charges(self):
        page = self.pages[1]
        self._button(page, "Calculate full-density charges and spin populations", self.compute_charges)
        self._button(page, "Colour atoms by charge", lambda: self.colour_atoms("charge"))
        self._button(page, "Colour atoms by spin population", lambda: self.colour_atoms("spin"))
        self._button(page, "Clear analysis colours / highlights", self.clear_highlights)

    def compute_charges(self):
        path, method, text = self.source.text().strip(), self.method.currentText(), self.fragments.toPlainText()
        def calculate():
            wave = sa.load_wavefunction(path, need_orbitals=False)
            result = sa.atomic_charge_spin(wave, method, sa.parse_fragments(text, len(wave.atom_info)))
            result["atom_info"] = wave.atom_info
            return result
        self._run(calculate, self._show_charges)

    def _show_charges(self, result):
        self._charge_result = result; page = self.pages[1]
        rows = [[f"{_symbol(atom[0])}{i + 1}", result["nuclear"][i], result["alpha"][i], result["beta"][i], result["electrons"][i], result["charge"][i], result["spin"][i]] for i, atom in enumerate(result["atom_info"])]
        rows += [[name, None, None, None, v["electrons"], v["charge"], v["spin"]] for name, v in result["fragments"].items()]
        page.show_table(["Atom / fragment", "Effective Z", "Alpha", "Beta", "Electrons", "Charge (e)", "Spin (alpha-beta)"], rows)
        page.summary.setText(f"{result['method']}, complete source density. Electrons: {result['total_electrons']:.6f}; total charge: {result['charge'].sum():.6f} e; spin population: {result['total_spin']:.6f}. ECP core electrons are excluded consistently; signed populations are not clipped.")
        page.figure.clear(); axes = page.figure.subplots(2, 1, sharex=True)
        x = np.arange(1, len(result["charge"]) + 1)
        axes[0].bar(x, result["charge"]); axes[0].set_ylabel("Charge (e)")
        axes[1].bar(x, result["spin"]); axes[1].set_ylabel("Alpha - beta"); axes[1].set_xlabel("Atom number")
        page.canvas.draw_idle()

    def colour_atoms(self, field):
        result = self._charge_result
        if result is None or not self.viewer.cubes:
            raise ValueError("Calculate charges first, then select the matching molecular cube.")
        cube = self.viewer.cubes[self.viewer.current_cube_index]
        atoms = np.array(result["atom_info"], dtype=float)
        xyz = cube["coordinates"] * (sa.BOHR_TO_ANGSTROM if cube["unit_bohr"] else 1)
        if not np.array_equal(cube["atoms"], atoms[:, 0]) or not np.allclose(xyz, atoms[:, 1:], atol=1e-4):
            raise ValueError("The shown molecule must match the source geometry and atom order.")
        values = result[field]; limit = max(float(np.max(np.abs(values))), 1e-8)
        rgb = np.round(colormaps["coolwarm"]((values / limit + 1) / 2)[:, :3] * 255).astype(np.uint8)
        self.viewer._analysis_atom_colors = dict(cube_id=cube.get("id"), colors=rgb)
        self.viewer.set_molecule_theme("Ball and Stick"); self.viewer._rebuild_molecule()
        self.status.setText(f"Atoms coloured by {result['method']} {field}: blue = negative, red = positive, scale +/-{limit:.4g}.")

    def clear_highlights(self):
        self.viewer._analysis_atom_colors = None
        if self.viewer.plotter is not None:
            self.viewer.plotter.remove_actor("analysis-selected-points")
            if self.viewer.cubes:
                self.viewer._rebuild_molecule()


    def _build_difference(self):
        page = self.pages[2]; self.diff_a, self.diff_b = self._cube_combo(), self._cube_combo()
        _row(page.controls, "Density A:", self.diff_a, "Density B:", self.diff_b)
        self.diff_direction = _combo(["X", "Y", "Z", "Atom A to atom B"])
        self.direction_a, self.direction_b = QSpinBox(), QSpinBox()
        _row(page.controls, "Projection:", self.diff_direction, "Atom A:", self.direction_a, "Atom B:", self.direction_b)
        self.expected = _double(-100000, 100000, 1, 6); self.use_expected = QCheckBox("Compare integral A with expected:")
        _row(page.controls, self.use_expected, self.expected)
        self._button(page, "Measure density difference A - B", self.compute_difference)
        self._button(page, "Grid completeness / loaded-grid convergence", self.compute_diagnostics)
        self._button(page, "Add measured difference cube to viewer", self.add_difference)
        self._difference_result = None

    def compute_difference(self):
        self._require_kind(self.diff_a, "density"); self._require_kind(self.diff_b, "density")
        a, b = self._snapshot(self.diff_a), self._snapshot(self.diff_b)
        direction = np.eye(3)[min(self.diff_direction.currentIndex(), 2)]
        if self.diff_direction.currentIndex() == 3:
            coords = np.asarray(a["coordinates"])
            direction = coords[self.direction_b.value() - 1] - coords[self.direction_a.value() - 1]
        def calculate():
            result = sa.density_difference(a, b, direction)
            result["cube"] = a
            return result
        self._run(calculate, self._show_difference)

    def _show_difference(self, result):
        self._difference_result = result; page = self.pages[2]; ang = sa.BOHR_TO_ANGSTROM
        centre = lambda v: "undefined" if v is None else ", ".join(f"{x * ang:.5f}" for x in v)
        page.summary.setText(f"Integral gain: {result['gain']:.6f} e; loss: {result['loss']:.6f} e; net A-B: {result['net']:.6f} e. Gain centre (angstrom): {centre(result['gain_centre'])}; loss centre: {centre(result['loss_centre'])}. Positive/negative regions describe redistribution; they are not attachment/detachment density matrices.")
        x, y = result["position"] * ang, result["profile"] / ang
        page.show_table(["Projected position (angstrom)", "Plane-integrated difference (e/angstrom)", "Cumulative difference (e)"], zip(x, y, result["cumulative"]))
        page.figure.clear(); axes = page.figure.subplots(2, 1, sharex=True)
        axes[0].plot(x, y); axes[0].axhline(0, color="gray", linewidth=.5); axes[0].set_ylabel("Difference (e/angstrom)")
        axes[1].plot(x, result["cumulative"]); axes[1].set_ylabel("Cumulative (e)"); axes[1].set_xlabel("Projected position (angstrom)")
        page.canvas.draw_idle()

    def compute_diagnostics(self):
        a, b = self._snapshot(self.diff_a), self._snapshot(self.diff_b)
        rec = self._record(self.diff_a)
        idx = next(i for i, c in enumerate(self.viewer.cubes) if c is rec)
        kind = self.viewer._iso_weight_for(idx)
        self._require_kind(self.diff_b, kind)
        expected = self.expected.value() if self.use_expected.isChecked() else 1.0 if kind == "orbital" else None
        self._run(lambda: (sa.grid_diagnostics(a, kind, expected), sa.grid_diagnostics(b, kind)), self._show_diagnostics)

    def _show_diagnostics(self, result):
        page = self.pages[2]; a, b = result
        page.summary.setText(f"Integrals A/B: {a['integral']:.7g} / {b['integral']:.7g}; change: {b['integral'] - a['integral']:.5g}. Boundary-layer absolute-weight fractions: {100*a['boundary_fraction']:.3f}% / {100*b['boundary_fraction']:.3f}%. Compare convergence only for grids of the same field/state. Boundary weight and normalization are diagnostics, not certified error bounds.")
        page.show_table(["Grid", "Kind", "Integral", "Expected", "Error", "Boundary fraction", "dx (bohr)", "dy", "dz"], [[label, r["kind"], r["integral"], r["expected"], r["error"], r["boundary_fraction"], *r["spacing_bohr"]] for label, r in zip(("A", "B"), result)])
        page.figure.clear(); axis = page.figure.subplots(); axis.bar(["A", "B"], [a["integral"], b["integral"]]); axis.set_ylabel("Integrated field"); page.canvas.draw_idle()

    def add_difference(self):
        if self._difference_result is None:
            raise ValueError("Measure a density difference first.")
        r = self._difference_result; cube = self.viewer._cube_like(r["cube"], r["data"])
        cube["iso_weight"] = "density"
        i = self.viewer._append_cube_to_list("Measured_DENSITY_difference", cube, unsaved=True)
        self.viewer._select_cube(i); self.refresh_inputs()

    def _build_matching(self):
        page = self.pages[3]
        self.match_source = QLineEdit(self.source.text()); browse = QPushButton("Browse source B...")
        self.match_source.setPlaceholderText("Same as source A when blank")
        browse.clicked.connect(lambda: self._browse(self.match_source))
        _row(page.controls, "Source B:", self.match_source, browse)
        self.match_group_a, self.match_group_b = self._group_combo(), self._group_combo()
        _row(page.controls, "Group A:", self.match_group_a, "Group B:", self.match_group_b)
        self._button(page, "Match ordered-AO orbital groups", self.compute_matching)
        self.match_cube_a, self.match_cube_b = self._cube_combo(), self._cube_combo()
        self.match_align = QCheckBox("Rigidly align atom coordinates (preserve atom indices)")
        _row(page.controls, "Orbital cube A:", self.match_cube_a, "B:", self.match_cube_b)
        page.controls.addWidget(self.match_align)
        self._button(page, "Compare these two orbital grids", self.compute_grid_matching)

    def compute_matching(self):
        pa, pb, spin = self.source.text().strip(), self.match_source.text().strip(), self.spin.currentText()
        pb = pb or pa
        da, db = self._group_details(self.match_group_a), self._group_details(self.match_group_b)
        if da:
            pa = _source_of(da) or pa
        if db:
            pb = _source_of(db) or pb
        if any(d and d.get("spin", spin) != spin for d in (da, db)):
            raise ValueError("Select the spin shared by both orbital groups.")
        def calculate():
            a, b = sa.load_wavefunction(pa, spin), sa.load_wavefunction(pb, spin)
            ga = sa.orbitals_from_details(a, da) if da else None
            gb = sa.orbitals_from_details(b, db) if db else None
            return sa.compare_wavefunctions(a, b, ga, gb)
        self._run(calculate, self._show_matching)

    def _show_matching(self, result):
        page = self.pages[3]
        rows = [[result["indices_a"][i], result["indices_b"][j], score, phase] for i, j, score, phase in result["matches"]]
        page.show_table(["Orbital A", "Orbital B", "Squared normalized overlap", "Relative phase"], rows)
        notes = [f"A {[result['indices_a'][i] for i in g['a']]}: principal overlaps " + ", ".join(f"{s:.5f}" for s in g["singular_values"]) for g in result["groups"]]
        page.summary.setText("Maximum-overlap one-to-one correspondence. Phase is reported without changing coefficients. Degenerate groups may rotate internally. " + " | ".join(notes))
        page.figure.clear(); axis = page.figure.subplots()
        image = axis.imshow(result["scores"], origin="lower", aspect="auto", vmin=0, vmax=1)
        page.figure.colorbar(image, ax=axis, label="Squared normalized overlap")
        axis.set_xlabel("Group B column (0-based)"); axis.set_ylabel("Group A column (0-based)")
        page.canvas.draw_idle()

    def compute_grid_matching(self):
        self._require_kind(self.match_cube_a, "orbital"); self._require_kind(self.match_cube_b, "orbital")
        a, b = self._snapshot(self.match_cube_a), self._snapshot(self.match_cube_b); align = self.match_align.isChecked()
        self._run(lambda: sa.compare_orbital_cubes(a, b, align), self._show_grid_matching)

    def _show_grid_matching(self, result):
        page = self.pages[3]
        page.show_table(["Overlap", "Squared overlap", "Phase", "A probability inside B grid", "Alignment RMSD (angstrom)"], [[result["amplitude"], result["score"], result["phase"], result["a_coverage"], None if result["rmsd_bohr"] is None else result["rmsd_bohr"] * sa.BOHR_TO_ANGSTROM]])
        page.summary.setText("Real-space overlap uses interpolation and finite grids; inspect coverage and normalization. Alignment changes sample coordinates only. Atom indices and all AO coefficients remain unchanged.")
        page.figure.clear(); axis = page.figure.subplots(); axis.bar(["Squared overlap", "A coverage"], [result["score"], result["a_coverage"]]); page.canvas.draw_idle()

    def _build_nci(self):
        page = self.pages[4]; self.nci_cube = self._cube_combo()
        self.nci_cutoff, self.nci_smax = _double(.001, .5, .05), _double(.1, 10, 2)
        _row(page.controls, "Total density:", self.nci_cube, "rho cutoff (e/bohr^3):", self.nci_cutoff, "s maximum:", self.nci_smax)
        self._button(page, "Calculate NCI scatter plot", self.compute_nci)
        self._button(page, "Generate NCI surfaces in viewer", self.add_nci_surfaces)
        self._button(page, "Export complete NCI / selected region CSV", self.export_nci)
        page.controls.addWidget(QLabel("Drag a rectangle in the plot to highlight that region in 3D. Scatter display is sampled; selection uses all eligible grid points."))

    def compute_nci(self):
        cube = self._snapshot(self.nci_cube); cutoff, smax = self.nci_cutoff.value(), self.nci_smax.value()
        def calculate():
            result = sa.nci_scatter(cube, cutoff, smax); result["cube"] = cube
            result["rho_cutoff"] = cutoff
            return result
        self._run(calculate, self._show_nci)

    def _show_nci(self, result):
        self._nci_result = result; self._nci_selected = None; page = self.pages[4]
        if self._selector is not None:
            self._selector.disconnect_events()
        page.figure.clear(); axis = page.figure.subplots()
        axis.scatter(result["x"], result["y"], c=result["x"], cmap="jet", vmin=-result["rho_cutoff"], vmax=result["rho_cutoff"], s=2, rasterized=True)
        axis.set_xlabel("sign(lambda_2) rho (e/bohr^3)"); axis.set_ylabel("Reduced density gradient s")
        self._selector = RectangleSelector(axis, self._select_nci, useblit=False, button=[1], interactive=True)
        page.show_table(["Flat grid index (sample)", "sign(lambda_2) rho", "s"], zip(result["displayed"], result["x"], result["y"]))
        page.summary.setText(f"{len(result['indices'])} eligible points; {len(result['displayed'])} displayed. Negative signed density: attractive character; positive: repulsive character. NCI colours do not quantify interaction energy.")
        page.canvas.draw_idle()

    def _select_nci(self, start, end):
        if start.xdata is None or end.xdata is None:
            return
        box = (min(start.xdata, end.xdata), max(start.xdata, end.xdata), min(start.ydata, end.ydata), max(start.ydata, end.ydata))
        idx = sa.nci_selection(self._nci_result, box); self._nci_selected = idx
        cube = self._nci_result["cube"]
        i = next((i for i, c in enumerate(self.viewer.cubes) if c.get("id") == cube.get("id")), None)
        if i is None:
            self.status.setText("The analysed cube has been removed; refresh inputs."); return
        self.viewer._select_cube(i)
        show = idx[::max(1, int(np.ceil(len(idx) / 10000)))]
        self.viewer.plotter.remove_actor("analysis-selected-points")
        if len(show):
            self.viewer.plotter.add_points(sa.grid_points(cube, show), color="magenta", point_size=5,
                                          name="analysis-selected-points", render_points_as_spheres=True)
        self.viewer.plotter.render()
        self.status.setText(f"Selected {len(idx)} NCI grid points; showing up to 10000 in 3D.")

    def add_nci_surfaces(self):
        if self._nci_result is None:
            raise ValueError("Calculate the NCI scatter plot first; its cutoffs will be used for the surfaces.")
        result = self._nci_result; cube = result["cube"]
        meta = {k: cube[k] for k in ("origin", "spacing", "dimensions", "atoms", "coordinates", "bonds", "unit_bohr")}
        i = self.viewer._append_cube_to_list("NCI_RDG", dict(meta, data=result["s"]), unsaved=True)
        j = self.viewer._append_cube_to_list("NCI_SIGN_L2_RHO", dict(meta, data=result["signed"]), unsaved=True)
        self.viewer.cubes[i]["isovalue"] = 0.5
        self.viewer.set_surface_map(i, j, cmap="jet", clim=(-result["rho_cutoff"], result["rho_cutoff"]), title="sign(l2)*rho (au)")
        self.viewer._select_cube(i); self.refresh_inputs()

    def export_nci(self):
        if self._nci_result is None:
            raise ValueError("Compute the NCI scatter plot first.")
        path, _ = QFileDialog.getSaveFileName(self, "Export NCI points", os.path.join(default_dir(), "nci.csv"), "CSV (*.csv)")
        if not path:
            return
        result = self._nci_result; idx = result["indices"] if self._nci_selected is None else self._nci_selected
        def write():
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f); writer.writerow(["flat_grid_index", "sign_lambda2_rho_au", "s"])
                for start in range(0, len(idx), 50000):
                    sel = idx[start:start + 50000]
                    writer.writerows(zip(sel, result["signed"].ravel()[sel], result["s"].ravel()[sel]))
            return len(idx)
        self._run(write, lambda n: self.status.setText(f"Exported {n} NCI points to {path}"))

    def _build_profiles(self):
        page = self.pages[5]; self.profile_cube = self._cube_combo()
        self.profile_a, self.profile_b = QSpinBox(), QSpinBox()
        self.profile_extension = _double(0, 20, .5)
        _row(page.controls, "Cube:", self.profile_cube, "Atom A:", self.profile_a, "Atom B:", self.profile_b)
        _row(page.controls, "Bond-line extension (angstrom):", self.profile_extension)
        self._button(page, "Sample the atom A - atom B line", self.compute_bond_profile)
        self.profile_radius = _double(.01, 30, 2)
        self.profile_directions = QSpinBox(); self.profile_directions.setRange(32, 8192); self.profile_directions.setValue(512)
        _row(page.controls, "Spherical radius about A (angstrom):", self.profile_radius, "Angular samples:", self.profile_directions)
        self._button(page, "Calculate spherical average and enclosed integral", self.compute_spherical_profile)

    def compute_bond_profile(self):
        cube = self._snapshot(self.profile_cube); a, b = self.profile_a.value() - 1, self.profile_b.value() - 1
        extension = self.profile_extension.value()
        self._run(lambda: sa.bond_profile(cube, a, b, extension_angstrom=extension), self._show_bond_profile)

    def _show_bond_profile(self, result):
        page = self.pages[5]; x = result["distance"] * sa.BOHR_TO_ANGSTROM
        page.summary.setText(f"Straight atom-to-atom line, length {result['length'] * sa.BOHR_TO_ANGSTROM:.5f} angstrom. {100 * result['coverage']:.2f}% of samples inside grid; values outside remain undefined. This is a directional profile, not a QTAIM bond path.")
        page.show_table(["Distance from atom A (angstrom)", "Raw field (au)"], zip(x, result["values"]))
        page.figure.clear(); axis = page.figure.subplots(); axis.plot(x, result["values"])
        axis.axvline(0, color="gray", linestyle="--"); axis.axvline(result["length"] * sa.BOHR_TO_ANGSTROM, color="gray", linestyle="--")
        axis.set_xlabel("Distance from atom A (angstrom)"); axis.set_ylabel("Raw field (au)"); page.canvas.draw_idle()

    def compute_spherical_profile(self):
        record = self._record(self.profile_cube); cube = self._snapshot(self.profile_cube)
        i = next(i for i, c in enumerate(self.viewer.cubes) if c is record)
        kind = self.viewer._iso_weight_for(i)
        atom, radius, directions = self.profile_a.value() - 1, self.profile_radius.value(), self.profile_directions.value()
        self._run(lambda: sa.spherical_profile(cube, atom, radius, directions=directions, kind=kind), self._show_spherical_profile)

    def _show_spherical_profile(self, result):
        page = self.pages[5]; x = result["radius"] * sa.BOHR_TO_ANGSTROM
        label = "Orbital probability" if result["kind"] == "orbital" else "Electron / signed spin density"
        page.summary.setText(f"Spherical average of {label.lower()}; cumulative integral at outer radius: {result['cumulative'][-1]:.6f}. Minimum angular grid coverage: {100 * result['coverage'].min():.2f}%. Missing samples contribute zero; a truncated sphere underestimates the integral. Increase angular sampling to check convergence.")
        page.show_table(["Radius (angstrom)", "Spherical average (au)", "Shell integral per bohr", "Cumulative integral", "Angular coverage"], zip(x, result["average"], result["shell"], result["cumulative"], result["coverage"]))
        page.figure.clear(); axes = page.figure.subplots(2, 1, sharex=True)
        axes[0].plot(x, result["shell"] / sa.BOHR_TO_ANGSTROM); axes[0].set_ylabel("Shell integral / angstrom")
        axes[1].plot(x, result["cumulative"]); axes[1].set_ylabel("Enclosed integral"); axes[1].set_xlabel("Radius (angstrom)")
        page.canvas.draw_idle()
