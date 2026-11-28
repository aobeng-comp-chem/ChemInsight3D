"""Orbital-picker dialogs for NBO, fchk and Molden sources, the worker threads
that compute their cubes, and the localization, density and energy-diagram
tools they open."""
import os
import time
from dialogs import energy_diagram as energy_diagram_dialog
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QSlider, QCheckBox, QPushButton,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QRadioButton,
    QGroupBox, QSpinBox, QDialog, QGridLayout, QScrollArea, QStackedWidget, QProgressBar,
    QAbstractItemView
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QSignalBlocker
from elements import ELEMENT_DATA
from ui_common import _DialogCenterFilter, grid_quality_of, make_grid_quality_combo
from source_details import _build_source_details


# ── Cube-generation progress (shared by the NBO / fchk / Molden dialogs) ──────

def _format_duration(seconds):
    """Format seconds as '45 sec', '3 min 15 sec' or '1 h 05 min'."""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} sec"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {seconds} sec"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


class _CubeWorkerThread(QThread):
    """
    Base for worker threads that produce a list of cube grids.

    cube_progress carries (done, total, time.monotonic()) from the
    progress_callback of grid_utils.evaluate_orbital_grids. Qt queues the
    signal to the GUI thread, so receivers never touch widgets from the worker.
    """
    # Lists of result dicts go out as `object`: a pyqtSignal(list) converts the
    # dicts through Qt types and copies them, so the cubes of one run would no
    # longer share one source_details dict (and a population analysis stored
    # on it would show for one of them only).
    finished      = pyqtSignal(object)   # list of result dicts (in-memory grids)
    error         = pyqtSignal(str)    # emits error message string
    progress      = pyqtSignal(str)    # emits status text
    cube_progress = pyqtSignal(int, int, float)

    def _report_cube_progress(self, done, total):
        self.cube_progress.emit(done, total, time.monotonic())


class _CubeProgressPanel(QWidget):
    """
    Progress bar, 'Generating cube i of n' line and estimated time remaining
    for one run of cube generation. Hidden until start().

    The percentage counts finished cubes only. The time estimate is
    grid_utils.estimate_remaining_seconds: actual elapsed time divided by the
    cubes finished so far, recomputed on every completion. A 1 s timer counts
    it down between completions.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self._bar = QProgressBar()
        self._step_label = QLabel("")
        self._eta_label = QLabel("")
        for lbl in (self._step_label, self._eta_label):
            lbl.setStyleSheet("color:#a6adc8; font-size:9pt;")
        lay.addWidget(self._bar)
        lay.addWidget(self._step_label)
        lay.addWidget(self._eta_label)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._refresh)
        self._active = False
        self._done = self._total = 0
        self._started = self._last_done_at = None
        self.hide()

    def _set_bar_color(self, rgba):
        self._bar.setStyleSheet(
            "QProgressBar { border:1px solid #45475a; border-radius:4px; "
            "               background:#313244; color:#cdd6f4; text-align:center; }"
            f"QProgressBar::chunk {{ background:{rgba}; border-radius:3px; }}")

    def start(self):
        """Show the panel; it stays busy until the first cube starts."""
        self._active = True
        self._done = self._total = 0
        self._started = self._last_done_at = None
        self._set_bar_color("rgba(137, 180, 250, 0.6)")
        self._bar.setRange(0, 0)   # busy indicator while the basis loads / orbitals localize
        self._bar.setFormat("")
        self._step_label.setText("Preparing cube generation…")
        self._eta_label.setText("")
        self.show()
        self._timer.start()

    def on_cube_progress(self, done, total, at):
        """Slot for _CubeWorkerThread.cube_progress."""
        if not self._active:
            return
        self._total = total
        if done == 0:
            self._started = at
        else:
            self._done = done
            self._last_done_at = at
        self._refresh()

    def _refresh(self):
        if not self._active or self._started is None:
            return
        done, total = self._done, self._total
        percent = int(100 * done / total) if total else 100
        self._bar.setRange(0, max(total, 1))
        self._bar.setValue(done)
        self._bar.setFormat(f"{done} / {total} cubes  ({percent}%)")

        if done >= total:
            self._step_label.setText(f"All {total} cubes generated, finishing up…")
            self._eta_label.setText("")
            return
        self._step_label.setText(
            f"Generating cube {done + 1} of {total}  ·  Progress: {percent}%")

        from grid_utils import estimate_remaining_seconds
        now = time.monotonic()
        remaining = estimate_remaining_seconds(
            done, total, self._started, self._last_done_at, now)
        if remaining is None:
            self._eta_label.setText(
                "Estimated time remaining: available after the first cube  "
                f"({_format_duration(now - self._started)} elapsed)")
        elif remaining > 0:
            self._eta_label.setText(
                f"Estimated time remaining: ~{_format_duration(remaining)}")
        else:
            self._eta_label.setText(
                "Estimated time remaining: taking longer than estimated…")

    def finish(self):
        """Mark the run as complete: 100 % and the total time taken."""
        if not self._active:
            return
        self._active = False
        self._timer.stop()
        total = self._total or self._done
        self._bar.setRange(0, max(total, 1))
        self._bar.setValue(max(total, 1))
        self._bar.setFormat(f"{total} / {total} cubes  (100%)")
        self._set_bar_color("rgba(166, 227, 161, 0.6)")
        elapsed = time.monotonic() - self._started if self._started is not None else 0.0
        self._step_label.setText(
            f"✓ Finished: {total} cube(s) generated in {_format_duration(elapsed)}")
        self._eta_label.setText("")

    def fail(self):
        """Mark the run as failed, keeping the count of cubes that did finish."""
        if not self._active:
            return
        self._active = False
        self._timer.stop()
        done, total = self._done, self._total
        self._set_bar_color("rgba(243, 139, 168, 0.6)")
        if self._started is None or not total:
            self._bar.setRange(0, 1)
            self._bar.setValue(0)
            self._bar.setFormat("Failed")
            self._step_label.setText("✗ Cube generation failed before any cube was generated")
        else:
            self._bar.setRange(0, total)
            self._bar.setValue(done)
            self._bar.setFormat(f"{done} / {total} cubes  (failed)")
            self._step_label.setText(
                f"✗ Cube generation failed after {done} of {total} cube(s); "
                "no cubes were loaded")
        self._eta_label.setText("")


# ── NBO compute thread ────────────────────────────────────────────────────────

class _ComputeThread(_CubeWorkerThread):
    """Worker thread: runs compute_cube_data without blocking the GUI."""

    def __init__(self, basis_path, key_path, orbital_indices, spin,
                 grid_quality, ext_dist, parent=None):
        super().__init__(parent)
        self.basis_path      = basis_path
        self.key_path        = key_path
        self.orbital_indices = orbital_indices
        self.spin            = spin
        self.grid_quality    = grid_quality
        self.ext_dist        = ext_dist

    def run(self):
        try:
            import nbo_read as _nr
            from scipy.constants import physical_constants
            bohr_const = physical_constants['Bohr radius'][0] * 1e10

            self.progress.emit("Loading and normalising basis set…")
            basis, coords, atom_info = _nr.load_basis_headless(self.basis_path)

            # Report which engine will be used
            try:
                import electron_density_opt_omp
                engine = "C++ OpenMP"
            except ImportError:
                engine = "Python (NumPy)"
            self.progress.emit(
                f"Computing {len(self.orbital_indices)} orbital(s) "
                f"using {engine}…")

            selected_indices = list(self.orbital_indices)
            selected_cmos = _nr.load_cmos_headless(
                self.key_path, selected_indices, self.spin)
            results = _nr.compute_cube_data(
                basis, coords, atom_info,
                selected_indices, self.key_path, self.spin,
                self.grid_quality, self.ext_dist, bohr_const,
                precomputed_cmos=selected_cmos,
                progress_callback=self._report_cube_progress,
            )
            try:
                ene_a, occ_a, ene_b, occ_b = \
                    _nr.get_orbital_energies_and_occupations(
                        self.key_path, self.basis_path)
                if self.spin.lower().startswith('b'):
                    energies, occupations = ene_b, occ_b
                else:
                    energies, occupations = ene_a, occ_a
            except Exception:
                energies = occupations = None

            details = _build_source_details(
                "NBO", self.key_path, self.spin,
                basis, atom_info, selected_indices, selected_cmos,
                energies=energies, occupations=occupations,
                context={"basis_source_path": self.basis_path})
            for r in results:
                r["source_details"] = details
            self.finished.emit(results)   # list of dicts
        except Exception as e:
            import traceback
            self.error.emit(traceback.format_exc())


_LOCALIZE_SOURCE_LABELS = {"nbo": "NBO", "fchk": "fchk", "molden": "Molden"}


class _LocalizeThread(QThread):
    """
    Worker thread: localization_io.localize_source -- the localization only,
    no grids. One shared thread class for all three source formats; the
    per-format branching (incl. the NBO ".40 key file" rule) lives inside
    localize_source. Results are cached there, so asking again with the same
    options returns at once.
    """
    localized = pyqtSignal(object)    # the localize_source() dict
    error     = pyqtSignal(str)
    progress  = pyqtSignal(str)

    def __init__(self, path, spin, space, orbital_range, seed=0, method="pm", parent=None):
        super().__init__(parent)
        self.path          = path
        self.spin          = spin
        self.space         = space
        self.orbital_range = orbital_range
        self.seed          = seed
        self.method        = method

    def run(self):
        try:
            import localization_io as _loc
            label = _loc.LOCALIZATION_METHOD_LABELS[self.method]
            self.progress.emit(f"Localizing {self.space} orbitals ({label})…")
            result = _loc.localize_source(
                self.path, spin=self.spin, space=self.space,
                orbital_range=self.orbital_range, seed=self.seed, method=self.method)
            self.localized.emit(result)
        except Exception:
            import traceback
            self.error.emit(traceback.format_exc())


class _LocalizedCubesThread(_CubeWorkerThread):
    """
    Worker thread: cube grids for the chosen orbitals of a localize_source()
    result (localization_io.compute_localized_cubes), with the same
    source_details the other orbital sources attach.
    """

    def __init__(self, localized, numbers, grid_quality, ext_dist, parent=None):
        super().__init__(parent)
        self.localized    = localized
        self.numbers      = list(numbers)
        self.grid_quality = grid_quality
        self.ext_dist     = ext_dist

    def run(self):
        try:
            import localization_io as _loc
            from scipy.constants import physical_constants
            bohr_const = physical_constants['Bohr radius'][0] * 1e10
            loc = self.localized

            self.progress.emit(f"Computing {len(self.numbers)} localized orbital(s)…")
            cubes = _loc.compute_localized_cubes(
                loc, self.numbers, grid_quality=self.grid_quality,
                ext_dist=self.ext_dist, bohr_const=bohr_const,
                progress_callback=self._report_cube_progress)

            # label_base has no '.' before LOC: _build_source_details() recovers
            # the label base with os.path.splitext(), which would otherwise
            # misparse ".LOC_<space>" as a file extension and desync these
            # per-orbital labels from the cube labels (breaking the
            # population-info lookup in _current_population_summary(), which
            # matches on label equality).
            details = _build_source_details(
                _LOCALIZE_SOURCE_LABELS.get(loc["source_type"], loc["source_type"]),
                loc["label_base"], loc["spin"],
                loc["final_basis"], loc["atom_info"],
                self.numbers, [loc["localized_cmo"][:, n - 1] for n in self.numbers],
                energies=loc["energies"], occupations=loc["occupations"],
                overlap=loc["overlap"], fock=loc["fock"],
                # NBO sources offer a choice of basis (AO, NAO, NBO, ...) for the
                # population analysis, asked when population info is shown.
                precompute_population=loc["source_type"] != "nbo",
                context={
                    "basis_source_path": loc["path"],
                    "localization": {
                        "space": loc["space"],
                        "method": loc.get("method", "pm"),
                        "n_occ": loc["n_occ"],
                        "seed": loc["seed"],
                    },
                },
            )
            for cube in cubes:
                cube["source_details"] = details
            self.progress.emit(f"{len(cubes)} localized orbital(s) ready")
            self.finished.emit(cubes)
        except Exception:
            import traceback
            self.error.emit(traceback.format_exc())


# The usual molecular surface for showing the electrostatic potential: the
# 0.001 e/bohr^3 density isosurface.
ESP_SURFACE_ISOVALUE = 0.001


class _SpinDensityComputeThread(QThread):
    """
    Worker thread: runs density_analysis.compute_spin_density_cube_data
    without blocking the GUI. One shared thread class for all three source
    formats, same rationale as _LocalizeThread.
    """
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, path, grid_quality, ext_dist, density_types, parent=None):
        super().__init__(parent)
        self.path          = path
        self.grid_quality  = grid_quality
        self.ext_dist      = ext_dist
        self.density_types = list(density_types)

    def run(self):
        try:
            from analysis import density as _da
            from scipy.constants import physical_constants
            bohr_const = physical_constants['Bohr radius'][0] * 1e10

            # "esp" is not a density: it asks for the electrostatic potential
            # as well, shown on the total density surface.
            want_esp = "esp" in self.density_types
            types = [t for t in self.density_types if t != "esp"]
            if want_esp and "total" not in types:
                types.append("total")
            self.progress.emit(f"Computing {', '.join(types)} density…")
            result = _da.compute_spin_density_cube_data(
                self.path, grid_quality=self.grid_quality,
                ext_dist=self.ext_dist, bohr_const=bohr_const,
                density_type=types,
            )
            if want_esp:
                from analysis import esp as _esp
                self.progress.emit("Computing the electrostatic potential…")
                pot = _esp.esp_cube_data(self.path, grid_quality=self.grid_quality,
                                         ext_dist=self.ext_dist, bohr_const=bohr_const)
                total = result["cubes"]["total"]
                total["isovalue_hint"] = ESP_SURFACE_ISOVALUE
                total["surface_map_hint"] = {"source_label": pot["label"], "cmap": "RdBu",
                                             "clim": None, "title": "ESP (au)"}
                result["esp"] = pot
            self.progress.emit("Density ready")
            self.finished.emit(result)
        except Exception:
            import traceback
            self.error.emit(traceback.format_exc())


class _DensityTypeDialog(QDialog):
    """
    Small modal: pick one or more densities to load -- alpha, beta, total
    (alpha + beta), and/or spin (alpha - beta). Shared by the
    NBO/fchk/molden orbital-picker dialogs, same rationale as
    _LocalizeOptionsDialog.

    Always opens, even for closed-shell systems -- there alpha == beta,
    so total is the only non-degenerate density and it's offered as the
    sole (locked-on) checkbox rather than skipping the dialog outright.
    """

    _OPTIONS = (
        ("alpha", "Alpha density"),
        ("beta", "Beta density"),
        ("total", "Total density (alpha + beta)"),
        ("spin", "Spin density (alpha − beta)"),
    )

    def __init__(self, is_open_shell, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Choose Density")
        self.setStyleSheet(getattr(parent, "DARK", ""))

        layout = QVBoxLayout(self)

        self._checkboxes = {}
        if is_open_shell:
            layout.addWidget(QLabel("Choose one or more densities to load:"))
            offered = self._OPTIONS
        else:
            layout.addWidget(QLabel(
                "Closed-shell system — alpha equals beta, so total "
                "density is the only one available."
            ))
            offered = (("total", "Total density"),)

        for key, text in offered:
            cb = QCheckBox(text)
            layout.addWidget(cb)
            self._checkboxes[key] = cb

        if is_open_shell:
            self._checkboxes["spin"].setChecked(True)
        else:
            self._checkboxes["total"].setChecked(True)
            self._checkboxes["total"].setEnabled(False)

        esp_cb = QCheckBox("Electrostatic potential, shown on the total density surface")
        esp_cb.setToolTip("Adds the total density and an ESP cube; the density's "
                          "0.001 isosurface is coloured by the potential")
        layout.addWidget(esp_cb)
        self._checkboxes["esp"] = esp_cb

        btn_row = QHBoxLayout()
        ok_btn = QPushButton("Compute")
        cancel_btn = QPushButton("Cancel")
        btn_row.addStretch()
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

        def _sync_ok_enabled():
            ok_btn.setEnabled(any(cb.isChecked() for cb in self._checkboxes.values()))

        for cb in self._checkboxes.values():
            cb.toggled.connect(_sync_ok_enabled)
        _sync_ok_enabled()

        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)

    def selection(self):
        """Return the list of selected density_type strings."""
        return [
            key for key, _ in self._OPTIONS + (("esp", ""),)
            if key in self._checkboxes and self._checkboxes[key].isChecked()
        ]


class _LocalizeOptionsDialog(QDialog):
    """
    Small modal: pick the localization method (Pipek-Mezey or Boys) and
    which orbital subspace to localize.
    Shared by the NBO/fchk/molden orbital-picker dialogs -- grid quality
    and extension are NOT asked here, the caller reuses whatever it already
    has configured (quality_combo/ext_slider) rather than duplicating that UI.
    """

    def __init__(self, max_orbitals, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Localize Orbitals")
        # The shared DARK stylesheet has no QRadioButton rule (none of the
        # picker dialogs used radio buttons before this one), so it falls
        # back to Qt's default dark text on this dialog's dark background.
        self.setStyleSheet(getattr(parent, "DARK", "") + """
            QRadioButton {
                color: #e0e0e0;
                spacing: 8px;
                font-size: 10pt;
            }
            QRadioButton::indicator {
                width: 16px;
                height: 16px;
                border: 2px solid #475569;
                border-radius: 8px;
                background: #1e2937;
            }
            QRadioButton::indicator:checked {
                background: #3b82f6;
                border: 2px solid #60a5fa;
            }
        """)

        import localization_io as _loc

        layout = QVBoxLayout(self)
        method_row = QHBoxLayout()
        method_row.addWidget(QLabel("Method:"))
        self.method_combo = QComboBox()
        for m in _loc.LOCALIZATION_METHODS:
            self.method_combo.addItem(_loc.LOCALIZATION_METHOD_LABELS[m], m)
        self.method_combo.setToolTip(
            "Pipek-Mezey: maximizes Mulliken atomic charges.\n"
            "Boys: makes orbital centroids far apart (compact orbitals).")
        method_row.addWidget(self.method_combo, 1)
        layout.addLayout(method_row)
        layout.addWidget(QLabel("Orbital subspace:"))

        self.occ_radio     = QRadioButton("Occupied orbitals")
        self.valence_radio = QRadioButton("Outer occupied (valence) orbitals only — auto core/valence split")
        self.virt_radio    = QRadioButton("Virtual (unoccupied) orbitals")
        self.range_radio   = QRadioButton("Explicit range (1-based, inclusive)")
        self.occ_radio.setChecked(True)
        for rb in (self.occ_radio, self.valence_radio, self.virt_radio, self.range_radio):
            layout.addWidget(rb)

        range_row = QHBoxLayout()
        range_row.addWidget(QLabel("First:"))
        self.first_spin = QSpinBox()
        self.first_spin.setRange(1, max(1, max_orbitals))
        self.first_spin.setValue(1)
        range_row.addWidget(self.first_spin)
        range_row.addWidget(QLabel("Last:"))
        self.last_spin = QSpinBox()
        self.last_spin.setRange(1, max(1, max_orbitals))
        self.last_spin.setValue(max(1, max_orbitals))
        range_row.addWidget(self.last_spin)
        range_row.addStretch()
        layout.addLayout(range_row)

        def _sync_range_enabled():
            enabled = self.range_radio.isChecked()
            self.first_spin.setEnabled(enabled)
            self.last_spin.setEnabled(enabled)

        for rb in (self.occ_radio, self.valence_radio, self.virt_radio, self.range_radio):
            rb.toggled.connect(_sync_range_enabled)
        _sync_range_enabled()

        btn_row = QHBoxLayout()
        ok_btn = QPushButton("Localize")
        cancel_btn = QPushButton("Cancel")
        btn_row.addStretch()
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)

    def method(self):
        """'pm' or 'boys'."""
        return self.method_combo.currentData()

    def selection(self):
        """Return (space, orbital_range) ready for localize_orbitals()."""
        if self.occ_radio.isChecked():
            return "occupied", None
        if self.valence_radio.isChecked():
            return "occupied_valence", None
        if self.virt_radio.isChecked():
            return "virtual", None
        return "range", (self.first_spin.value(), self.last_spin.value())


class _LocalizedOrbitalPickerDialog(QDialog):
    """
    Pick which localized orbitals to display, like the MO picker: one row per
    localized orbital (number, energy, occupation and the atoms it sits on),
    nothing checked at first, and grids are computed only for the checked
    ones. Grid quality and extension come from the orbital picker that
    started the localization.
    """
    _UNIT_FACTORS = {"Ha": 1.0, "eV": 27.2114, "kcal/mol": 627.509}
    _UNIT_FORMATS = {"Ha": "{:10.4f}", "eV": "{:9.3f}", "kcal/mol": "{:10.2f}"}

    def __init__(self, localized, grid_quality, ext_dist, parent=None):
        super().__init__(parent)
        self.localized    = localized
        self.grid_quality = grid_quality
        self.ext_dist     = ext_dist
        self.results      = []
        self._thread      = None
        self._unit        = "Ha"
        self._checkboxes  = []
        self._energy_labels = []
        n = len(localized["orbital_indices"])
        self.setWindowTitle(f"Select Localized Orbitals — {localized['label_base']}")
        self.setMinimumWidth(760)
        self.setMinimumHeight(640)
        self.setStyleSheet(getattr(parent, "DARK", ""))

        layout = QVBoxLayout(self)
        header = QLabel(
            f"<b>{n} localized orbital(s)</b>&nbsp;&nbsp;"
            f"<span style='color:#7dd3fc'>{localized['space']}, {localized['spin']}</span>"
            "&nbsp;&nbsp;Check the ones to display; grids are computed only for those.")
        header.setWordWrap(True)
        layout.addWidget(header)

        top = QHBoxLayout()
        top.addWidget(QLabel("Energy unit:"))
        self.unit_combo = QComboBox(); self.unit_combo.addItems(list(self._UNIT_FACTORS))
        self.unit_combo.currentTextChanged.connect(self._on_unit_changed)
        top.addWidget(self.unit_combo)
        top.addStretch()
        layout.addLayout(top)

        quick = QHBoxLayout()
        all_btn, none_btn = QPushButton("Select All"), QPushButton("Select None")
        all_btn.clicked.connect(lambda: self._set_checked(range(1, n + 1)))
        none_btn.clicked.connect(lambda: self._set_checked([]))
        quick.addWidget(all_btn); quick.addWidget(none_btn)
        quick.addWidget(QLabel("Range:"))
        self.range_edit = QLineEdit(); self.range_edit.setPlaceholderText("1,3,5-12")
        range_btn = QPushButton("Apply")
        range_btn.clicked.connect(lambda: self._set_checked(_parse_index_ranges(self.range_edit.text())))
        quick.addWidget(self.range_edit); quick.addWidget(range_btn)
        quick.addWidget(QLabel("Centred on:"))
        self.atom_combo = QComboBox()
        for a in sorted({c[0][0] for c in localized["centres"]}):
            self.atom_combo.addItem(self._atom_name(a), a)
        self.atom_combo.setToolTip("Select the localized orbitals whose largest share is on this atom")
        atom_btn = QPushButton("Select")
        atom_btn.clicked.connect(self._select_by_atom)
        quick.addWidget(self.atom_combo); quick.addWidget(atom_btn)
        quick.addStretch()
        layout.addLayout(quick)

        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner = QWidget(); inner.setObjectName("inner_widget")
        grid = QGridLayout(inner); grid.setVerticalSpacing(2); grid.setHorizontalSpacing(18)
        for col, title in enumerate(("", "Energy", "Occupation", "Centred on")):
            head = QLabel(f"<b>{title}</b>"); grid.addWidget(head, 0, col)
        mono = "font-family:Consolas,monospace; font-size:10pt; color:#cdd6f4;"
        occupations = localized["occupations"]
        for i in range(n):
            cb = QCheckBox(f"LMO {i + 1}")
            cb.toggled.connect(self._update_count)
            self._checkboxes.append(cb)
            energy = QLabel(""); energy.setStyleSheet(mono)
            self._energy_labels.append(energy)
            occ = QLabel("—" if occupations is None else f"{occupations[i]:5.3f}")
            occ.setStyleSheet(mono)
            where = QLabel(self._centres_text(localized["centres"][i]))
            where.setStyleSheet(mono)
            for col, w in enumerate((cb, energy, occ, where)):
                grid.addWidget(w, i + 1, col)
        grid.setColumnStretch(3, 1)
        scroll.setWidget(inner)
        layout.addWidget(scroll, stretch=1)
        self._on_unit_changed(self._unit)

        self.count_label = QLabel("")
        layout.addWidget(self.count_label)
        layout.addWidget(QLabel(
            f"Grid: {grid_quality} points along the widest axis, extension {ext_dist:.1f} bohr "
            "(from the orbital picker)"))
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color:#a6adc8; font-size:9pt;")
        layout.addWidget(self.status_label)
        self.cube_progress_panel = _CubeProgressPanel()
        layout.addWidget(self.cube_progress_panel)

        buttons = QHBoxLayout()
        self.cancel_btn = QPushButton("Cancel")
        self.compute_btn = QPushButton("▶  Compute Selected Orbitals")
        self.compute_btn.setStyleSheet(
            "QPushButton { background:#89b4fa; color:#1e1e2e; font-weight:bold; "
            "              padding:8px 20px; border-radius:5px; font-size:10pt; }")
        self.cancel_btn.clicked.connect(self.reject)
        self.compute_btn.clicked.connect(self._start_compute)
        buttons.addStretch(); buttons.addWidget(self.cancel_btn); buttons.addWidget(self.compute_btn)
        layout.addLayout(buttons)
        self._update_count()

    def _atom_name(self, atom_index):
        z = int(self.localized["atom_info"][atom_index][0])
        symbol = ELEMENT_DATA.get(z, (f"Z{z}",))[0]
        return f"{symbol}{atom_index + 1}"

    def _centres_text(self, centres):
        return "  ·  ".join(f"{self._atom_name(a)} {100 * f:3.0f}%" for a, f in centres)

    def _on_unit_changed(self, unit):
        self._unit = unit
        factor, fmt = self._UNIT_FACTORS[unit], self._UNIT_FORMATS[unit]
        for label, energy in zip(self._energy_labels, self.localized["energies"]):
            label.setText(f"{fmt.format(float(energy) * factor)} {unit}")

    def selected_numbers(self):
        return [i + 1 for i, cb in enumerate(self._checkboxes) if cb.isChecked()]

    def _set_checked(self, numbers):
        wanted = set(numbers)
        for i, cb in enumerate(self._checkboxes):
            with QSignalBlocker(cb):
                cb.setChecked(i + 1 in wanted)
        self._update_count()

    def _select_by_atom(self):
        atom = self.atom_combo.currentData()
        self._set_checked([i + 1 for i, c in enumerate(self.localized["centres"])
                           if c[0][0] == atom])

    def _update_count(self, *_):
        k = len(self.selected_numbers())
        self.count_label.setText(f"{k} of {len(self._checkboxes)} selected")
        self.compute_btn.setEnabled(k > 0 and self._thread is None)

    def _start_compute(self):
        numbers = self.selected_numbers()
        if not numbers:
            return
        self.compute_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        self._thread = _LocalizedCubesThread(
            self.localized, numbers, self.grid_quality, self.ext_dist, parent=self)
        self._thread.progress.connect(self.status_label.setText)
        self._thread.cube_progress.connect(self.cube_progress_panel.on_cube_progress)
        self._thread.finished.connect(self._on_done)
        self._thread.error.connect(self._on_error)
        self.cube_progress_panel.start()
        self._thread.start()

    def _on_done(self, cubes):
        self.cube_progress_panel.finish()
        self.results = list(cubes)
        self.accept()

    def _on_error(self, msg):
        self._thread = None
        self.cube_progress_panel.fail()
        self.status_label.setText("✗ Computation failed")
        self.cancel_btn.setEnabled(True)
        self._update_count()
        QMessageBox.critical(self, "Computation Error", msg)


def _parse_index_ranges(text):
    """'1,3,5-12' -> {1, 3, 5, ..., 12}; malformed parts are skipped."""
    numbers = set()
    for part in text.split(','):
        part = part.strip()
        try:
            if '-' in part:
                a, b = map(int, part.split('-'))
                numbers.update(range(a, b + 1))
            elif part:
                numbers.add(int(part))
        except ValueError:
            pass
    return numbers


def _start_localization(picker, path):
    """
    "Localize Orbitals…" in an orbital picker (NBO, fchk or Molden): ask for
    the subspace, localize in the background without computing any grids,
    then let the user pick which localized orbitals to display. The picker
    needs nbas, quality_combo, ext_slider, spin_combo, compute_btn,
    status_label, cubes_ready and _on_compute_error.
    """
    dlg = _LocalizeOptionsDialog(picker.nbas, parent=picker)
    _DialogCenterFilter.center(dlg)
    if dlg.exec_() != QDialog.Accepted:
        return
    space, orbital_range = dlg.selection()
    method = dlg.method()
    spin = "beta" if (picker.spin_combo and picker.spin_combo.currentIndex() == 1) else "alpha"

    picker.compute_btn.setEnabled(False)
    picker.status_label.setText(f"Localizing {space} orbitals…")
    thread = _LocalizeThread(path, spin, space, orbital_range, method=method, parent=picker)
    picker._localize_thread = thread
    thread.progress.connect(picker.status_label.setText)
    thread.localized.connect(lambda loc: _pick_localized_orbitals(picker, loc))
    thread.error.connect(picker._on_compute_error)
    thread.start()


def _open_energy_diagram(picker):
    """
    "Energy Diagram…" in an orbital picker (NBO, fchk or Molden): a window of
    energy levels and density of states whose levels tick and untick the
    picker's checkboxes. The picker needs ene_/occ_alpha and _beta,
    is_open_shell, _checkboxes(_beta) and _energy_unit. One window per
    picker, kept and reshown, so its checkbox connections are made once.
    """
    dlg = getattr(picker, "_energy_diagram", None)
    if dlg is not None:
        dlg.show(); dlg.raise_(); dlg.activateWindow()
        return dlg
    open_shell = (picker.is_open_shell and picker.ene_beta is not None
                  and len(picker.ene_beta) > 0)
    spins = [("α" if open_shell else "MO", picker.ene_alpha, picker.occ_alpha)]
    boxes = [picker._checkboxes]
    if open_shell:
        spins.append(("β", picker.ene_beta, picker.occ_beta))
        boxes.append(picker._checkboxes_beta)

    def toggle(s, i):
        if i < len(boxes[s]):
            # Show the spin whose orbital was picked (open shell only).
            button = getattr(picker, "_beta_btn" if s else "_alpha_btn", None)
            if button is not None and not button.isChecked():
                button.click()
            boxes[s][i].setChecked(not boxes[s][i].isChecked())

    def is_selected(s, i):
        return i < len(boxes[s]) and boxes[s][i].isChecked()

    name = os.path.basename(getattr(picker, "source_path", None) or "")
    dlg = energy_diagram_dialog.EnergyDiagramDialog(
        spins, unit=getattr(picker, "_energy_unit", "Ha"), on_toggle=toggle,
        is_selected=is_selected, title=f"Orbital Energies — {name}".rstrip(" —"),
        parent=picker)
    # Select All / Occupied / Range in the picker repaint the highlights,
    # once per batch of checkbox changes.
    for cb in [cb for group in boxes for cb in group]:
        cb.toggled.connect(dlg.schedule_redraw)
    picker._energy_diagram = dlg
    dlg.show()
    return dlg


def _pick_localized_orbitals(picker, localized):
    """Show the localized orbitals; emit the computed cubes and close the picker."""
    picker.compute_btn.setEnabled(True)
    n = len(localized["orbital_indices"])
    picker.status_label.setText(f"{n} localized orbital(s) ready — choose which to display")
    dlg = _LocalizedOrbitalPickerDialog(
        localized, grid_quality_of(picker.quality_combo),
        picker.ext_slider.value() / 10.0, parent=picker)
    _DialogCenterFilter.center(dlg)
    if dlg.exec_() == QDialog.Accepted and dlg.results:
        picker.cubes_ready.emit(dlg.results)
        picker.accept()
    else:
        picker.status_label.setText(
            "No localized orbitals loaded. Localize Orbitals… with the same options "
            "reopens the list without localizing again.")


class _OrbitalPickerBase(QDialog):
    """
    Orbital selection dialog shared by the NBO, fchk and Molden pickers: one
    row per orbital with its energy and occupation (alpha and beta pages for
    an open shell), quick selection, grid settings, and Compute, Localize,
    Density and Energy Diagram.

    A subclass loads the orbitals (_load_orbital_data sets nbas, is_open_shell
    and the energies and occupations) and makes the compute thread. It can
    also change the header's type label, the window's minimum size, and the
    file that localization and density read.
    """
    cubes_ready = pyqtSignal(object)   # list of in-memory result dicts (see _CubeWorkerThread)

    # Modern dark theme with better contrast and readability
    DARK = """
        QDialog {
            background: #0f1117;
            color: #e0e0e0;
        }
        QLabel {
            color: #e0e0e0;
        }
        QGroupBox {
            color: #7dd3fc;
            border: 1px solid #334155;
            border-radius: 8px;
            margin-top: 10px;
            padding-top: 12px;
            background: #1a2332;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 12px;
            color: #7dd3fc;
            padding: 0 6px;
        }
        QCheckBox {
            color: #e0e0e0;
            spacing: 8px;
            font-size: 10pt;
        }
        QCheckBox::indicator {
            width: 18px;
            height: 18px;
            border: 2px solid #475569;
            border-radius: 4px;
            background: #1e2937;
        }
        QCheckBox::indicator:checked {
            background: #3b82f6;
            border: 2px solid #60a5fa;
        }
        QPushButton {
            background: #1e2937;
            color: #e0e0e0;
            border: 1px solid #475569;
            border-radius: 6px;
            padding: 8px 16px;
            font-weight: 500;
        }
        QPushButton:hover {
            background: #334155;
            border: 1px solid #64748b;
        }
        QPushButton:pressed {
            background: #3b82f6;
            color: white;
        }
        QComboBox {
            background: #1e2937;
            color: #e0e0e0;
            border: 1px solid #475569;
            border-radius: 6px;
            padding: 6px 10px;
        }
        QComboBox:hover {
            border: 1px solid #64748b;
        }
        QSlider::groove:horizontal {
            background: #334155;
            height: 6px;
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            background: #60a5fa;
            width: 16px;
            height: 16px;
            margin: -5px 0;
            border-radius: 8px;
            border: 2px solid #1e2937;
        }
        QScrollArea {
            border: 1px solid #334155;
            background: #0f1117;
            border-radius: 6px;
        }
        QWidget#inner_widget {
            background: #0f1117;
        }
        QLabel[rich="true"] {
            font-family: 'Consolas', 'Courier New', monospace;
            font-size: 9.5pt;
            padding: 4px 8px;
            background: #1a2332;
            border-radius: 4px;
        }
    """
    # Conversion factors from Hartree, and the format of each unit
    _UNIT_FACTORS = {"Ha": 1.0, "eV": 27.2114, "kcal/mol": 627.509}
    _UNIT_FORMATS = {"Ha": "{:10.4f}", "eV": "{:9.3f}", "kcal/mol": "{:10.2f}"}
    MIN_SIZE = (720, 680)

    _TOGGLE_STYLE = (
        "QPushButton { border:1px solid #334155; padding:5px 28px;"
        "              font-weight:bold; font-size:10pt; border-radius:0; }"
        "QPushButton:checked { background:#89b4fa; color:#1e1e2e;"
        "                      border-color:#89b4fa; }"
        "QPushButton:!checked { background:#1a2332; color:#a6adc8; }"
    )

    def __init__(self, source_path, parent=None):
        super().__init__(parent)
        self.source_path = source_path
        self._thread = None
        self._compute_start_time = None  # Timer for cube generation
        self._checkboxes = []          # alpha (or closed-shell) checkboxes
        self._checkboxes_beta = []     # beta checkboxes (open-shell only)
        self._info_labels = []         # alpha info QLabel list
        self._info_labels_beta = []    # beta  info QLabel list
        self._energy_unit = "Ha"       # current display unit
        self._spin_stack = None        # QStackedWidget for open-shell toggle
        self.spin_combo = None         # hidden alpha/beta combo (open-shell only)

        self.ene_alpha = None
        self.occ_alpha = None
        self.ene_beta = None
        self.occ_beta = None
        self.is_open_shell = False
        self.nbas = 0

        self.setWindowTitle(f"Select Orbitals — {os.path.basename(source_path)}")
        self.setMinimumWidth(self.MIN_SIZE[0])
        self.setMinimumHeight(self.MIN_SIZE[1])
        self.setStyleSheet(self.DARK)

        self._load_orbital_data()
        self._build_ui()

    # ── What a source supplies ───────────────────────────────────────────────
    def _load_orbital_data(self):
        raise NotImplementedError

    def _make_compute_thread(self, indices, spin, grid_quality, ext_dist):
        raise NotImplementedError

    def _type_label(self):
        return "CMO"

    def _localization_path(self):
        """The file localization and density are computed from."""
        return self.source_path

    # ── UI ───────────────────────────────────────────────────────────────────
    def _has_beta(self):
        return self.is_open_shell and self.ene_beta is not None and len(self.ene_beta) > 0

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # ── Header ─────────────────────────────────────────────────────────────
        header = QLabel(
            f"<b>{os.path.basename(self.source_path)}</b>&nbsp;&nbsp;"
            f"<span style='color:#7dd3fc'>Type: {self._type_label()}</span>&nbsp;&nbsp;"
            f"<span style='color:#a6e3a1'>Orbitals: {self.nbas}</span>"
        )
        if self.is_open_shell:
            header.setText(header.text() +
                           "&nbsp;&nbsp;<span style='color:#fab387'>Open Shell (α / β)</span>")
        header.setWordWrap(True)
        header.setStyleSheet("font-size: 11pt; padding: 6px 8px;")
        layout.addWidget(header)

        # ── Top controls row: unit selector ───────────────────────────────────
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Energy unit:"))
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(["Ha", "eV", "kcal/mol"])
        self.unit_combo.setFixedWidth(110)
        self.unit_combo.currentTextChanged.connect(self._on_unit_changed)
        top_row.addWidget(self.unit_combo)
        top_row.addStretch()
        layout.addLayout(top_row)

        # ── Orbital list group ────────────────────────────────────────────────
        orb_group = QGroupBox(f"Orbitals  ({self.nbas} total)")
        orb_layout = QVBoxLayout(orb_group)
        orb_layout.setSpacing(6)

        # Quick-selection toolbar
        quick_row = QHBoxLayout()
        all_btn  = QPushButton("Select All")
        none_btn = QPushButton("Select None")
        occ_btn  = QPushButton("Select Occupied Only")
        range_edit = QLineEdit(); range_edit.setPlaceholderText("1,3,5-12")
        range_btn  = QPushButton("Apply")
        localize_btn = QPushButton("Localize Orbitals…")
        spin_density_btn = QPushButton("Density…")
        for w in (all_btn, none_btn, occ_btn):
            quick_row.addWidget(w)
        quick_row.addWidget(QLabel("Range:"))
        quick_row.addWidget(range_edit)
        quick_row.addWidget(range_btn)
        quick_row.addWidget(localize_btn)
        quick_row.addWidget(spin_density_btn)
        diagram_btn = QPushButton("Energy Diagram…")
        diagram_btn.setToolTip("Orbital energy levels and density of states; "
                               "click a level to select that orbital")
        diagram_btn.setEnabled(self.ene_alpha is not None and len(self.ene_alpha) > 0)
        diagram_btn.clicked.connect(lambda: _open_energy_diagram(self))
        diagram_btn.setVisible(False)    # hidden for now; delete this line to show it again
        quick_row.addWidget(diagram_btn)
        quick_row.addStretch()
        orb_layout.addLayout(quick_row)

        # ── Spin toggle bar (open-shell only) + stacked panels ────────────────
        alpha_panel = self._build_spin_panel(
            self.ene_alpha, self.occ_alpha, self._checkboxes, self._info_labels)
        if self._has_beta():
            orb_layout.addLayout(self._build_spin_toggle())
            self._spin_stack = QStackedWidget()
            self._spin_stack.addWidget(alpha_panel)
            self._spin_stack.addWidget(self._build_spin_panel(
                self.ene_beta, self.occ_beta, self._checkboxes_beta, self._info_labels_beta))
            self._spin_stack.setCurrentIndex(0)
            orb_layout.addWidget(self._spin_stack)
        else:
            orb_layout.addWidget(alpha_panel)

        layout.addWidget(orb_group, stretch=1)

        # ── Grid Settings ─────────────────────────────────────────────────────
        grid_group = QGroupBox("Grid Settings")
        gg = QGridLayout(grid_group)
        gg.addWidget(QLabel("Quality:"), 0, 0)
        self.quality_combo = make_grid_quality_combo()
        gg.addWidget(self.quality_combo, 0, 1)
        gg.addWidget(QLabel("Extension (bohr):"), 1, 0)
        ext_row = QHBoxLayout()
        self.ext_slider = QSlider(Qt.Horizontal)
        self.ext_slider.setRange(10, 120)
        self.ext_slider.setValue(45)
        self.ext_label = QLabel("4.5")
        self.ext_slider.valueChanged.connect(
            lambda v: self.ext_label.setText(f"{v/10:.1f}"))
        ext_row.addWidget(self.ext_slider)
        ext_row.addWidget(self.ext_label)
        gg.addLayout(ext_row, 1, 1)
        layout.addWidget(grid_group)

        # ── Status ────────────────────────────────────────────────────────────
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color:#a6adc8; font-size:9pt;")
        layout.addWidget(self.status_label)
        self.cube_progress_panel = _CubeProgressPanel()
        layout.addWidget(self.cube_progress_panel)

        # ── Action Buttons ────────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        self.compute_btn = QPushButton("▶  Compute Selected Orbitals")
        self.compute_btn.setStyleSheet(
            "QPushButton { background:#89b4fa; color:#1e1e2e; font-weight:bold; "
            "              padding:8px 20px; border-radius:5px; font-size:10pt; }")
        cancel_btn = QPushButton("Cancel")
        btn_row.addStretch()
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self.compute_btn)
        layout.addLayout(btn_row)

        # Connect signals
        all_btn.clicked.connect(self._select_all)
        none_btn.clicked.connect(self._select_none)
        occ_btn.clicked.connect(self._select_occupied)
        range_btn.clicked.connect(lambda: self._apply_range(range_edit.text()))
        localize_btn.clicked.connect(self._open_localize_dialog)
        spin_density_btn.clicked.connect(self._open_spin_density_dialog)
        self.compute_btn.clicked.connect(self._start_compute)
        cancel_btn.clicked.connect(self.reject)

    def _build_spin_toggle(self):
        """The Alpha | Beta button pair, with the hidden spin combo it drives."""
        toggle_row = QHBoxLayout()
        self._alpha_btn = QPushButton("α  Alpha")
        self._beta_btn  = QPushButton("β  Beta")
        for b in (self._alpha_btn, self._beta_btn):
            b.setCheckable(True)
        self._alpha_btn.setChecked(True)
        self._alpha_btn.setStyleSheet(
            self._TOGGLE_STYLE + "QPushButton { border-radius:4px 0 0 4px; }")
        self._beta_btn.setStyleSheet(
            self._TOGGLE_STYLE + "QPushButton { border-radius:0 4px 4px 0; }")
        toggle_row.addStretch()
        toggle_row.addWidget(self._alpha_btn)
        toggle_row.addWidget(self._beta_btn)
        toggle_row.addStretch()

        self.spin_combo = QComboBox()
        self.spin_combo.addItems(["Alpha", "Beta"])
        self.spin_combo.hide()

        def _switch_spin(idx):
            self._spin_stack.setCurrentIndex(idx)
            self.spin_combo.setCurrentIndex(idx)
            self._alpha_btn.setChecked(idx == 0)
            self._beta_btn.setChecked(idx == 1)

        self._alpha_btn.clicked.connect(lambda: _switch_spin(0))
        self._beta_btn.clicked.connect(lambda: _switch_spin(1))
        return toggle_row

    def _build_spin_panel(self, energies, occupations, cb_list, label_list):
        """Returns a QWidget with a scrollable list of orbital rows.
        cb_list and label_list are populated in-place."""
        container = QWidget()
        vlay = QVBoxLayout(container)
        vlay.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(340)
        inner = QWidget(); inner.setObjectName("inner_widget")
        glay = QGridLayout(inner)
        glay.setSpacing(2)
        n = self.nbas if energies is not None and len(energies) else 0
        for i in range(n):
            cb = QCheckBox(f"{i+1}")
            cb.setFixedWidth(52)
            cb_list.append(cb)
            lbl = QLabel()
            self._show_energy(lbl, i, energies, occupations)
            label_list.append(lbl)
            row_w = QWidget()
            rl = QHBoxLayout(row_w)
            rl.setContentsMargins(4, 1, 4, 1)
            rl.setSpacing(6)
            rl.addWidget(cb)
            rl.addWidget(lbl)
            rl.addStretch()
            glay.addWidget(row_w, i, 0)
        scroll.setWidget(inner)
        vlay.addWidget(scroll)
        return container

    # ── Energy labels ────────────────────────────────────────────────────────
    def _show_energy(self, label, idx, energies, occupations):
        """Energy and occupation of orbital idx in the current unit, coloured by occupation."""
        if energies is None or idx >= len(energies):
            label.setText(f"Orbital {idx+1}")
            color = "#cdd6f4"
        else:
            unit = self._energy_unit
            energy = float(energies[idx]) * self._UNIT_FACTORS[unit]
            occ = (float(occupations[idx])
                   if occupations is not None and idx < len(occupations) else 0.0)
            label.setText(f"{self._UNIT_FORMATS[unit].format(energy)} {unit}   occ = {occ:5.3f}")
            if occ > 1.5:
                color = "#a6e3a1"   # green  — fully occupied
            elif occ > 0.3:
                color = "#fab387"   # orange — partially occupied
            else:
                color = "#cdd6f4"   # default — virtual
        label.setStyleSheet(f"color:{color}; font-family:Consolas,monospace; font-size:10pt;")

    def _on_unit_changed(self, unit):
        """Slot: rewrite every energy label in the new unit."""
        self._energy_unit = unit
        for labels, energies, occupations in (
                (self._info_labels, self.ene_alpha, self.occ_alpha),
                (self._info_labels_beta, self.ene_beta, self.occ_beta)):
            for i, lbl in enumerate(labels):
                self._show_energy(lbl, i, energies, occupations)

    # ── Quick selection ──────────────────────────────────────────────────────
    def _showing_beta(self):
        return self._spin_stack is not None and self._spin_stack.currentIndex() == 1

    def _active_checkboxes(self):
        """Return checkboxes for the currently visible spin panel."""
        return self._checkboxes_beta if self._showing_beta() else self._checkboxes

    def _active_occ(self):
        """Return occupations array for the currently visible spin panel."""
        return self.occ_beta if self._showing_beta() else self.occ_alpha

    def _select_all(self):
        for cb in self._active_checkboxes():
            cb.setChecked(True)

    def _select_none(self):
        for cb in self._active_checkboxes():
            cb.setChecked(False)

    def _select_occupied(self):
        occ_arr = self._active_occ()
        for i, cb in enumerate(self._active_checkboxes()):
            occ = float(occ_arr[i]) if occ_arr is not None and i < len(occ_arr) else 0.0
            cb.setChecked(occ > 0.3)

    def _apply_range(self, text):
        if not text.strip():
            return
        active = self._active_checkboxes()
        for cb in active:
            cb.setChecked(False)
        for i in _parse_index_ranges(text):
            if 1 <= i <= len(active):
                active[i - 1].setChecked(True)

    def _selected_indices(self):
        """Return indices checked in the currently visible spin panel."""
        return [i + 1 for i, cb in enumerate(self._active_checkboxes()) if cb.isChecked()]

    def _spin(self):
        return "beta" if (self.spin_combo and self.spin_combo.currentIndex() == 1) else "alpha"

    # ── Localize, density, compute ───────────────────────────────────────────
    def _open_localize_dialog(self):
        _start_localization(self, self._localization_path())

    def _open_spin_density_dialog(self):
        dlg = _DensityTypeDialog(self.is_open_shell, parent=self)
        _DialogCenterFilter.center(dlg)
        if dlg.exec_() != QDialog.Accepted:
            return
        density_types = dlg.selection()

        grid_quality = grid_quality_of(self.quality_combo)
        ext_dist = self.ext_slider.value() / 10.0

        self.compute_btn.setEnabled(False)
        self.status_label.setText(f"Computing {', '.join(density_types)} density…")

        self._sd_thread = _SpinDensityComputeThread(
            self._localization_path(), grid_quality, ext_dist, density_types, parent=self)
        self._sd_thread.progress.connect(self.status_label.setText)
        self._sd_thread.finished.connect(self._on_spin_density_done)
        self._sd_thread.error.connect(self._on_compute_error)
        self._sd_thread.start()

    def _on_spin_density_done(self, result):
        self.compute_btn.setEnabled(True)
        cubes = result["cubes"]
        self.status_label.setText(f"✓ {', '.join(sorted(cubes))} density ready")
        self.cubes_ready.emit(list(cubes.values()) + ([result["esp"]] if result.get("esp") else []))
        self.accept()

    def _start_compute(self):
        indices = self._selected_indices()
        if not indices:
            QMessageBox.warning(self, "No Selection", "Please select at least one orbital.")
            return
        grid_quality = grid_quality_of(self.quality_combo)
        ext_dist = self.ext_slider.value() / 10.0

        self.compute_btn.setEnabled(False)
        self.status_label.setText(
            f"Computing {len(indices)} orbital(s) on {grid_quality}× grid…")

        self._thread = self._make_compute_thread(indices, self._spin(), grid_quality, ext_dist)
        self._thread.progress.connect(self.status_label.setText)
        self._thread.cube_progress.connect(self.cube_progress_panel.on_cube_progress)
        self.cube_progress_panel.start()
        self._thread.finished.connect(self._on_compute_done)
        self._thread.error.connect(self._on_compute_error)
        self._compute_start_time = time.time()  # Start timer
        self._thread.start()

        # Close the parent key file picker dialog after computation starts
        parent = self.parent()
        if parent and hasattr(parent, 'accept'):
            parent.accept()

    def _on_compute_done(self, results):
        self.compute_btn.setEnabled(True)
        elapsed = time.time() - self._compute_start_time if self._compute_start_time else 0
        time_str = f"{elapsed:.1f}s" if elapsed < 60 else f"{elapsed/60:.1f}m"
        self.status_label.setText(f"✓ {len(results)} orbital grid(s) ready  |  {time_str}")
        self.cube_progress_panel.finish()
        self.cubes_ready.emit(results)
        self.accept()

    def _on_compute_error(self, msg):
        self.compute_btn.setEnabled(True)
        self.status_label.setText("✗ Computation failed")
        self.cube_progress_panel.fail()
        QMessageBox.critical(self, "Computation Error", msg)


class _OrbitalPickerDialog(_OrbitalPickerBase):
    """Orbital picker for an NBO key file, with energies and occupations from the .47."""
    MIN_SIZE = (900, 720)

    def __init__(self, basis_path: str, key_path: str, parent=None):
        self.basis_path = basis_path
        self.key_path = key_path
        self.orbital_type = "UNKNOWN"
        super().__init__(key_path, parent)

    def _load_orbital_data(self):
        """Load orbital count, type, and compute energies + occupations"""
        try:
            import nbo_read as nr
            self.orbital_type, self.nbas, self.is_open_shell = nr.get_orbital_count(self.key_path)

            # Compute energies and occupations using Fock/Density from .47
            self.ene_alpha, self.occ_alpha, self.ene_beta, self.occ_beta = \
                nr.get_orbital_energies_and_occupations(self.key_path)

            print(f"✓ Loaded {self.nbas} orbitals from {os.path.basename(self.key_path)} "
                  f"({self.orbital_type}, {'open' if self.is_open_shell else 'closed'} shell)")
        except Exception as e:
            print(f"⚠ Failed to load orbital data: {e}")
            self.nbas = 0

    def _type_label(self):
        return self.orbital_type

    def _localization_path(self):
        # self.basis_path may be a sibling .31 (_KeyFilePickerDialog accepts
        # either as a starting point) -- localization and density need the
        # .47 file specifically (it holds $FOCK), as get_fock_matrix does.
        return os.path.splitext(self.basis_path)[0] + ".47"

    def _make_compute_thread(self, indices, spin, grid_quality, ext_dist):
        return _ComputeThread(self.basis_path, self.key_path, indices, spin,
                              grid_quality, ext_dist, parent=self)


class _KeyFilePickerDialog(QDialog):
    """
    Step 1: given a basis file path, show all sibling key files (same stem,
    different extension) and let the user pick one to proceed with.
    """
    cubes_ready = pyqtSignal(object)

    DARK = _OrbitalPickerBase.DARK

    # Extensions we know are NBO key files (exclude cube, basis, and plain text)
    _BASIS_EXTS = {'.47', '.31'}
    _SKIP_EXTS  = {'.cube', '.log', '.out', '.txt', '.py',
                   '.json', '.png', '.pdf', '.svg'}

    def __init__(self, basis_path, parent=None):
        super().__init__(parent)
        self.basis_path = basis_path
        self.setWindowTitle("Select Key File")
        self.setMinimumWidth(500)
        self.setStyleSheet(self.DARK)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        stem    = os.path.splitext(basis_path)[0]
        dirpath = os.path.dirname(basis_path) or '.'
        base    = os.path.basename(stem)

        layout.addWidget(QLabel(
            f"Basis file: <b>{os.path.basename(basis_path)}</b><br>"
            f"Looking for key files with stem <b>{base}</b> …"
        ))

        # Find all files with same stem, exclude basis and noise extensions
        import glob
        candidates = sorted(glob.glob(os.path.join(dirpath, base + '.*')))
        key_files  = []
        for p in candidates:
            ext = os.path.splitext(p)[1].lower()
            if ext in self._BASIS_EXTS or ext in self._SKIP_EXTS:
                continue
            key_files.append(p)

        if not key_files:
            layout.addWidget(QLabel(
                "<span style='color:#f38ba8;'>No key files found next to the basis file.<br>"
                "Make sure the NBO key files (.31, .32, .33 etc.) are in the same folder.</span>"))
            ok = QPushButton("OK"); ok.clicked.connect(self.reject)
            layout.addWidget(ok)
            return

        layout.addWidget(QLabel(
            f"Found <b>{len(key_files)}</b> key file(s). "
            "Double-click one to select orbitals:"))

        # List widget
        self.list_widget = QListWidget()
        self.list_widget.setStyleSheet(
            "QListWidget { background:#181825; border:1px solid #313244; "
            "              color:#cdd6f4; font-size:10pt; }"
            "QListWidget::item { padding:6px 8px; border-bottom:1px solid #313244; }"
            "QListWidget::item:selected { background:#89b4fa; color:#1e1e2e; font-weight:bold; }"
            "QListWidget::item:hover { background:#313244; }")
        self.list_widget.setSelectionMode(QAbstractItemView.SingleSelection)

        import nbo_read as _nr

        # Fast extension-based lookup: get orbital types without reading files.
        for path in key_files:
            # Fast path: get orbital type from file extension (no I/O)
            orb_type = _nr.get_orbital_type_from_extension(path)
            
            # Show filename and orbital type only if known, otherwise just filename
            if orb_type is not None:
                text = f"{os.path.basename(path)}    ·  {orb_type}"
            else:
                text = os.path.basename(path)
            
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, path)
            self.list_widget.addItem(item)

        self.list_widget.setCurrentRow(0)
        self.list_widget.itemDoubleClicked.connect(self._pick_item)
        layout.addWidget(self.list_widget)

        btn_row = QHBoxLayout()
        select_btn = QPushButton("Select →")
        select_btn.setStyleSheet(
            "QPushButton { background:#89b4fa; color:#1e1e2e; font-weight:bold; "
            "              border-radius:4px; padding:6px 16px; }"
            "QPushButton:hover { background:#b4d0fa; }")
        cancel_btn = QPushButton("Cancel")
        btn_row.addStretch()
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(select_btn)
        layout.addLayout(btn_row)

        select_btn.clicked.connect(self._pick_selected)
        cancel_btn.clicked.connect(self.reject)

    def _pick_item(self, item):
        self._open_orbital_dialog(item.data(Qt.UserRole))

    def _pick_selected(self):
        item = self.list_widget.currentItem()
        if item:
            self._open_orbital_dialog(item.data(Qt.UserRole))

    def _open_orbital_dialog(self, key_path):
        dlg = _OrbitalPickerDialog(self.basis_path, key_path, self)
        dlg.cubes_ready.connect(self._relay)
        dlg.exec_()

    def _relay(self, paths):
        self.cubes_ready.emit(paths)
        self.accept()


# ── fchk orbital picker ──────────────────────────────────────────────────────

class _FchkComputeThread(_CubeWorkerThread):
    """Worker thread: calls fchk_read.compute_cube_data_fchk without blocking the GUI."""

    def __init__(self, fchk_path, orbital_indices, spin,
                 grid_quality, ext_dist, parent=None):
        super().__init__(parent)
        self.fchk_path       = fchk_path
        self.orbital_indices = orbital_indices
        self.spin            = spin
        self.grid_quality    = grid_quality
        self.ext_dist        = ext_dist

    def run(self):
        try:
            import fchk_read as _fr
            from scipy.constants import physical_constants
            bohr_const = physical_constants['Bohr radius'][0] * 1e10

            try:
                import electron_density_opt_omp
                engine = "C++ OpenMP"
            except ImportError:
                engine = "Python (NumPy)"

            self.progress.emit(
                f"Computing {len(self.orbital_indices)} orbital(s) "
                f"using {engine}…")

            basis, coords, atom_info = _fr.load_basis_from_fchk(self.fchk_path)
            selected_indices = list(self.orbital_indices)
            _, nbas, _ = _fr.get_orbital_count_fchk(self.fchk_path)
            if selected_indices == list(range(1, nbas + 1)):
                selected_indices = _fr._sort_indices_by_energy(
                    self.fchk_path, spin=self.spin, ascending=True)
            selected_cmos = _fr.load_cmos_from_fchk(
                self.fchk_path, selected_indices, self.spin)
            results = _fr.compute_cube_data_fchk(
                self.fchk_path, selected_indices, self.spin,
                self.grid_quality, self.ext_dist, bohr_const,
                precomputed_cmos=selected_cmos,
                precomputed_basis=(basis, coords, atom_info),
                progress_callback=self._report_cube_progress,
            )
            try:
                ene_a, occ_a, ene_b, occ_b = \
                    _fr.get_orbital_energies_and_occupations_fchk(self.fchk_path)
                if self.spin.lower().startswith('b'):
                    energies, occupations = ene_b, occ_b
                else:
                    energies, occupations = ene_a, occ_a
            except Exception:
                energies = occupations = None

            details = _build_source_details(
                "fchk", self.fchk_path, self.spin,
                basis, atom_info, selected_indices, selected_cmos,
                energies=energies, occupations=occupations)
            for r in results:
                r["source_details"] = details
            self.finished.emit(results)
        except Exception:
            import traceback
            self.error.emit(traceback.format_exc())


class _FchkOrbitalPickerDialog(_OrbitalPickerBase):
    """Orbital picker for a .fchk (formatted Gaussian checkpoint) file."""

    def __init__(self, fchk_path, parent=None):
        self.fchk_path = fchk_path
        super().__init__(fchk_path, parent)

    def _load_orbital_data(self):
        try:
            import fchk_read as _fr
            _, self.nbas, self.is_open_shell = _fr.get_orbital_count_fchk(self.fchk_path)
            self.ene_alpha, self.occ_alpha, self.ene_beta, self.occ_beta = \
                _fr.get_orbital_energies_and_occupations_fchk(self.fchk_path)
            print(f"✓ fchk: {self.nbas} CMOs, "
                  f"{'open' if self.is_open_shell else 'closed'} shell")
        except Exception as e:
            print(f"⚠ Failed to load fchk orbital data: {e}")
            self.nbas = 0

    def _type_label(self):
        return "CMO (fchk)"

    def _make_compute_thread(self, indices, spin, grid_quality, ext_dist):
        return _FchkComputeThread(self.fchk_path, indices, spin,
                                  grid_quality, ext_dist, parent=self)


class _MoldenComputeThread(_CubeWorkerThread):
    """Worker thread: calls read_molden.compute_cube_data_molden without blocking the GUI."""

    def __init__(self, molden_path, orbital_indices, spin,
                 grid_quality, ext_dist, parent=None):
        super().__init__(parent)
        self.molden_path     = molden_path
        self.orbital_indices = orbital_indices
        self.spin            = spin
        self.grid_quality    = grid_quality
        self.ext_dist        = ext_dist

    def run(self):
        try:
            import read_molden as _mr
            from scipy.constants import physical_constants
            bohr_const = physical_constants['Bohr radius'][0] * 1e10

            try:
                import electron_density_opt_omp
                engine = "C++ OpenMP"
            except ImportError:
                engine = "Python (NumPy)"

            self.progress.emit(
                f"Computing {len(self.orbital_indices)} orbital(s) "
                f"using {engine}…")

            basis, coords, atom_info = _mr.load_basis_from_molden(self.molden_path)
            selected_indices = list(self.orbital_indices)
            selected_cmos = _mr.load_cmos_from_molden(
                self.molden_path, selected_indices, self.spin)
            results = _mr.compute_cube_data_molden(
                self.molden_path, selected_indices, self.spin,
                self.grid_quality, self.ext_dist, bohr_const,
                precomputed_cmos=selected_cmos,
                precomputed_basis=(basis, coords, atom_info),
                progress_callback=self._report_cube_progress,
            )
            try:
                ene_a, occ_a, ene_b, occ_b = \
                    _mr.get_orbital_energies_and_occupations_molden(self.molden_path)
                if self.spin.lower().startswith('b'):
                    energies, occupations = ene_b, occ_b
                else:
                    energies, occupations = ene_a, occ_a
            except Exception:
                energies = occupations = None

            details = _build_source_details(
                "Molden", self.molden_path, self.spin,
                basis, atom_info, selected_indices, selected_cmos,
                energies=energies, occupations=occupations)
            for r in results:
                r["source_details"] = details
            self.finished.emit(results)
        except Exception:
            import traceback
            self.error.emit(traceback.format_exc())


class _MoldenOrbitalPickerDialog(_OrbitalPickerBase):
    """Orbital picker for a .molden file."""

    def __init__(self, molden_path, parent=None):
        self.molden_path = molden_path
        super().__init__(molden_path, parent)

    def _load_orbital_data(self):
        try:
            import read_molden as _mr
            _, self.nbas, self.is_open_shell = \
                _mr.get_orbital_count_molden(self.molden_path)
            self.ene_alpha, self.occ_alpha, self.ene_beta, self.occ_beta = \
                _mr.get_orbital_energies_and_occupations_molden(self.molden_path)
            print(f"✓ molden: {self.nbas} CMOs, "
                  f"{'open' if self.is_open_shell else 'closed'} shell")
        except Exception as e:
            print(f"⚠ Failed to load molden orbital data: {e}")
            self.nbas = 0

    def _type_label(self):
        return "CMO (molden)"

    def _make_compute_thread(self, indices, spin, grid_quality, ext_dist):
        return _MoldenComputeThread(self.molden_path, indices, spin,
                                    grid_quality, ext_dist, parent=self)
