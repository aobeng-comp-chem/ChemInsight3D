"""
What the source file behind a cube holds.

SourceAnalysisMixin is one part of MultiCubeVisualizer (ChemInsight3D.py),
which inherits it; its methods use the viewer's state through self.
"""
import numpy as np
import vtk
import os
from dialogs import bond_orders as bond_order_dialog
from analysis import isosurface_fraction as isosurface_fraction
from PyQt5.QtWidgets import (
    QVBoxLayout, QComboBox, QLabel, QMessageBox, QDialog, QDialogButtonBox,
    QProgressDialog
)
from PyQt5.QtCore import Qt, QSignalBlocker
from source_details import _PopulationAnalysisThread
from dialogs.analysis import SourceDetailsDialog


class SourceAnalysisMixin:
    """
    The cube's details panel, the basis and coefficient tables, population
    analysis and bond orders.
    """

    # ── Cube metadata panel ───────────────────────────────────────────────────

    def _cube_metadata_text(self):
        if not self.cubes:
            return "No cube loaded."
        cube = self.cubes[self.current_cube_index]
        nx, ny, nz = cube['dimensions']
        dx, dy, dz = cube['spacing']
        unit = "Bohr" if cube['unit_bohr'] else "Å"
        b2a  = 0.529177 if cube['unit_bohr'] else 1.0
        dx_a, dy_a, dz_a = dx*b2a, dy*b2a, dz*b2a
        vol_voxel = dx_a * dy_a * dz_a
        d = cube['data']
        dmin, dmax, dmean = d.min(), d.max(), d.mean()
        iso = self.current_isovalue
        pct = 100.0 * iso / dmax if dmax > 0 else 0.0
        # Volume enclosed estimate (voxels above isovalue × voxel volume)
        vol_pos = float(np.sum(d >= iso) * vol_voxel)
        vol_neg = float(np.sum(d <= -iso) * vol_voxel)
        weight  = self._iso_weight_for(self.current_cube_index)
        enclosed = 100.0 * isosurface_fraction.enclosed_fraction(d, iso, weight)
        weight_name = "ψ²" if weight == 'orbital' else "|ρ|"
        fname   = os.path.basename(self.cube_files[self.current_cube_index])
        src = self.source_details or {}
        source_type = src.get("source_type")
        source_line = f"Source:     {source_type}\n" if source_type else ""
        table_line = "Tables:     Basis / coefficients ready\n" if source_type else ""
        return (
            f"File:       {fname}\n"
            f"{source_line}"
            f"Grid:       {nx} × {ny} × {nz}  ({nx*ny*nz:,} pts)\n"
            f"Voxel:      {dx_a:.4f} × {dy_a:.4f} × {dz_a:.4f} Å\n"
            f"Units:      {unit}\n"
            f"Atoms:      {len(cube['atoms'])}\n"
            f"Data min:   {dmin:.5f}\n"
            f"Data max:   {dmax:.5f}\n"
            f"Data mean:  {dmean:.5f}\n"
            f"Isovalue:   {iso:.4f}  ({pct:.1f}% of max)\n"
            f"Encloses:   {enclosed:.1f}% of {weight_name}\n"
            f"Vol (+iso): {vol_pos:.3f} Å³\n"
            f"Vol (−iso): {vol_neg:.3f} Å³\n"
            f"{table_line}".rstrip()
        )

    def refresh_metadata(self):
        if self.metadata_label:
            self.metadata_label.setText(self._cube_metadata_text())
        if self.iso_weight_combo:
            weight = self.cubes[self.current_cube_index].get('iso_weight') if self.cubes else None
            with QSignalBlocker(self.iso_weight_combo):
                self.iso_weight_combo.setCurrentIndex(max(0, self.iso_weight_combo.findData(weight)))
            self.iso_weight_combo.setEnabled(bool(self.cubes))
        if self.source_details_btn:
            self.source_details_btn.setEnabled(bool(self.source_details))
        if self.bond_orders_btn:
            self.bond_orders_btn.setEnabled(self._bond_order_source() is not None)

    def _set_source_details(self, details):
        self.source_details = details
        self.refresh_metadata()

    def show_source_details_dialog(self):
        if not self.source_details:
            QMessageBox.information(
                self.main_window,
                "Basis / Coefficients",
                "No basis-set details are available for the current data.\n"
                "Load orbitals from an NBO, fchk, or Molden source first."
            )
            return
        dlg = SourceDetailsDialog(self.source_details, self.main_window)
        dlg.exec_()

    # ── Population analysis ───────────────────────────────────────────────────

    def toggle_population_info(self, state):
        self.show_population_info = bool(state)
        if self.show_population_info and not self._request_population_analysis():
            self.show_population_info = False      # basis question cancelled
        self._update_population_overlay()
        self._sync_appearance_widgets()
        self.plotter.render()

    def _population_entry_for_current_cube(self):
        """
        The population record matching the cube on screen, or None.

        Cubes are matched to orbitals by file name, which is what the orbital
        'label' holds for a computed cube.
        """
        if not self.source_details:
            return None
        population = self.source_details.get("population_analysis")
        if not population:
            return None

        current_name = os.path.basename(self.cube_files[self.current_cube_index])
        target_index = None
        for orb in self.source_details.get("orbitals", []):
            if orb.get("label") == current_name:
                target_index = orb.get("index")
                break
        if target_index is None:
            return None

        for entry in population.get("orbitals", []):
            if entry.get("index") == target_index:
                return target_index, entry
        return None

    @staticmethod
    def _population_summary_lines(target_index, entry, basis_label=None, basis_note=None):
        """Format one orbital's population breakdown for the viewport overlay."""
        lines = [f"Orbital {target_index} Population"
                 + (f" ({basis_label} basis)" if basis_label else "")]
        if basis_note:
            lines.append(basis_note)
        energy = entry.get("energy")
        occ = entry.get("occupation")
        if energy is not None:
            lines.append(f"E = {energy:.4f} Ha")
        if occ is not None:
            lines.append(f"occ = {occ:.3f}")

        for contrib in entry.get("contribs", []):
            pct_total = contrib.get("percent", 0.0)
            if pct_total < 0.1:
                continue
            lines.append(
                f"{pct_total:6.3f}%  {contrib.get('symbol', '??')} "
                f"{contrib.get('atom', ''):<3d}  {contrib.get('hybrid', '')}"
            )
        return lines

    def _current_population_summary(self):
        found = self._population_entry_for_current_cube()
        if found is None:
            return None
        target_index, entry = found
        return "\n".join(self._population_summary_lines(
            target_index, entry, self.source_details.get("population_basis_label"),
            self.source_details.get("population_basis_note")))

    def _update_population_overlay(self):
        if self.population_actor:
            self.plotter.remove_actor(self.population_actor)
            self.population_actor = None
        if not self.show_population_info:
            return
        if self.source_details and self.source_details.get("_population_loading"):
            self.population_actor = self.plotter.add_text(
                "Computing population analysis...",
                position=(0.94, 0.08),
                viewport=True,
                font_size=10,
                color=self._title_color(),
                shadow=True,
            )
            if hasattr(self.population_actor, 'GetTextProperty'):
                self.population_actor.GetTextProperty().SetJustificationToRight()
                self.population_actor.GetTextProperty().SetVerticalJustificationToBottom()
            return

        text = self._current_population_summary()
        if not text:
            return
        import textwrap
        wrapped_lines = []
        for line in text.splitlines():
            wrapped_lines.extend(textwrap.wrap(line, width=40) or [line])
        self.population_actor = self.plotter.add_text(
            "\n".join(wrapped_lines),
            position=(0.94, 0.08),
            viewport=True,
            font_size=10,
            color=self._title_color(),
            shadow=True,
        )
        if hasattr(self.population_actor, 'GetTextProperty'):
            self.population_actor.GetTextProperty().SetJustificationToRight()
            self.population_actor.GetTextProperty().SetVerticalJustificationToBottom()

    @staticmethod
    def _warm_basis_cache(stem):
        """
        Parse the basis file beside *stem* once, to seed nbo_read's parse cache
        before the key files are listed.

        The parsed value itself is unused here -- the key-file labels below come
        from the file extension alone.  The call is kept because it primes the
        cache that a later population analysis of this source will hit.
        """
        import nbo_read as _nr
        try:
            for candidate in (stem + ".47", stem + ".31"):
                if not os.path.exists(candidate):
                    continue
                if os.path.splitext(candidate)[1].lower() == ".47":
                    return _nr.parse_file47(candidate)[0]
                return _nr.parse_file31(candidate)[0]
        except Exception:
            pass        # fall back to per-file parsing
        return None

    # Siblings of an NBO basis file that are never key files.
    _NBO_KEY_SKIP_EXTS = {
        ".31", ".47", ".cube", ".log", ".out", ".txt",
        ".py", ".json", ".png", ".pdf", ".svg",
    }

    def _nbo_basis_options(self):
        """
        Basis choices offered for population analysis of an NBO source: the AO
        basis plus one entry per sibling key file found next to it.
        """
        import glob

        import nbo_read as _nr

        options = []
        basis_source_path = self.source_details.get("basis_source_path")
        stem_source = basis_source_path or self.source_details.get("source_path")
        if not stem_source:
            return options

        stem = os.path.splitext(stem_source)[0]
        dirpath = os.path.dirname(stem_source) or "."
        base = os.path.basename(stem)
        self._warm_basis_cache(stem)

        for key_file in sorted(glob.glob(os.path.join(dirpath, base + ".*"))):
            if os.path.splitext(key_file)[1].lower() in self._NBO_KEY_SKIP_EXTS:
                continue
            # Fast extension-based lookup (no file I/O)
            orb_type = _nr.get_orbital_type_from_extension(key_file)
            name = os.path.basename(key_file)
            label = f"{orb_type} ({name})" if orb_type else f"Key basis ({name})"
            options.append((label, {"kind": "nbo_key", "key_path": key_file}))
        return options

    def _prompt_population_basis(self, basis_options, current=None):
        """
        Ask which basis to analyse in, with `current` (a value) preselected.
        Returns (label, value), or None if the user cancelled.
        """
        dlg = QDialog(self.main_window)
        dlg.setWindowTitle("Population Analysis Options")
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel("Select basis for population analysis:"))
        basis_combo = QComboBox()
        for label, value in basis_options:
            basis_combo.addItem(label, value)
            if value == current:
                basis_combo.setCurrentIndex(basis_combo.count() - 1)
        layout.addWidget(basis_combo)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        layout.addWidget(btns)
        if dlg.exec_() != QDialog.Accepted:
            return None
        return basis_combo.currentText(), basis_combo.currentData()

    def _start_population_thread(self, selected_basis, label="AO"):
        """Show the progress dialog and kick off the analysis worker."""
        self.source_details["_population_loading"] = True
        self.source_details["population_analysis"] = None
        self.source_details["population_basis"] = selected_basis
        # "NAO (water.33)" -> "NAO" for the viewport overlay heading
        self.source_details["population_basis_label"] = label.split(" (")[0]
        self.source_details.pop("population_basis_note", None)
        self.refresh_metadata()

        self._population_progress = QProgressDialog(
            "Computing population analysis...", None, 0, 0, self.main_window)
        self._population_progress.setWindowTitle("Population Analysis")
        self._population_progress.setCancelButton(None)
        self._population_progress.setMinimumDuration(0)
        self._population_progress.setWindowModality(Qt.WindowModal)
        self._population_progress.show()

        self._population_target = self.source_details    # the result belongs here,
        self._population_thread = _PopulationAnalysisThread(   # even after a cube switch
            self.source_details, selected_basis, self.main_window)
        self._population_thread.finished.connect(self._on_population_analysis_ready)
        self._population_thread.error.connect(self._on_population_analysis_error)
        self._population_thread.start()

    def _request_population_analysis(self):
        """
        Make sure population analysis for the current cube's orbitals is
        shown or on its way. Returns False only when the user cancelled the
        basis question.

        NBO sources offer a basis choice (AO plus one per sibling key file),
        asked every time population info is switched on, so an earlier
        result is never shown without asking; the same basis as last time
        reuses that result. Other sources have only the AO basis: an existing
        result is reused and nothing is asked.
        """
        details = self.source_details
        if not details:
            return True
        if self._population_thread is not None and self._population_thread.isRunning():
            return True

        basis_options = [("AO (Atomic Orbital)", "AO")]
        if str(details.get("source_type", "")).lower() == "nbo":
            basis_options.extend(self._nbo_basis_options())

        if len(basis_options) == 1:
            if details.get("population_analysis") is None:
                self._start_population_thread("AO", "AO")
            return True

        chosen = self._prompt_population_basis(basis_options, details.get("population_basis"))
        if chosen is None:
            return False
        self._population_choice = chosen
        label, value = chosen
        if value == details.get("population_basis") and details.get("population_analysis") is not None:
            return True
        self._start_population_thread(value, label)
        return True

    @staticmethod
    def _basis_kind(label):
        """'NAOs (water.33)' -> 'NAOs', 'AO (Atomic Orbital)' -> 'AO'."""
        return label.split(" (")[0]

    def _follow_population_to_current_cube(self):
        """
        Population info is on and the cube on screen may have changed: give
        its orbitals an analysis as well, without asking again, in the basis
        last chosen. NBO bases are matched by kind (e.g. 'NAOs'), since
        another source has its own key files; the question is asked only when
        that kind does not exist for this source. Orbitals from other sources
        get the AO analysis, as when the box is ticked.
        """
        details = self.source_details
        if not self.show_population_info or not details or details.get("_population_loading"):
            return
        if self._population_thread is not None and self._population_thread.isRunning():
            return      # _on_population_analysis_ready calls back here
        if str(details.get("source_type", "")).lower() != "nbo":
            if details.get("population_analysis") is None:
                self._start_population_thread("AO", "AO")
            return
        options = [("AO (Atomic Orbital)", "AO")] + self._nbo_basis_options()
        match = None
        if self._population_choice:
            chosen_label, chosen_value = self._population_choice
            # The very file chosen (same source), else the one option of the
            # same kind; a kind several files share ('Key basis') is ambiguous.
            match = next(((l, v) for l, v in options if v == chosen_value), None)
            if match is None:
                same_kind = [(l, v) for l, v in options
                             if self._basis_kind(l) == self._basis_kind(chosen_label)]
                match = same_kind[0] if len(same_kind) == 1 else None
        if match is None:
            if not self._request_population_analysis():
                self.show_population_info = False      # question cancelled
                self._sync_appearance_widgets()
            return
        label, value = match
        if details.get("population_basis") == value and details.get("population_analysis") is not None:
            return
        self._start_population_thread(value, label)

    def _clear_population_progress(self):
        if self._population_progress is not None:
            self._population_progress.close()
            self._population_progress.deleteLater()
            self._population_progress = None

    def _on_population_analysis_ready(self, population):
        self._clear_population_progress()
        target = getattr(self, "_population_target", None) or self.source_details
        fallback = (population or {}).get("basis_fallback")
        if target is not None:
            target.pop("_population_loading", None)
            target["population_analysis"] = population
            if fallback:
                # The chosen file was not a usable basis: say what is shown.
                target["population_basis_label"] = "AO"
                target["population_basis_note"] = f"{fallback['requested']} could not be used"
            else:
                target.pop("population_basis_note", None)
        if self._population_thread is not None:
            self._population_thread.deleteLater()
            self._population_thread = None
        # The cube may have changed while this ran; that one needs its own.
        self._follow_population_to_current_cube()
        self.refresh_metadata()
        self._update_population_overlay()
        self.plotter.render()
        if fallback:
            self._warn_basis_fallback(fallback)

    def _warn_basis_fallback(self, fallback):
        """Non-blocking warning that the chosen basis file could not be used."""
        if self.main_window is None:
            return
        box = QMessageBox(
            QMessageBox.Warning, "Population Analysis",
            f"{fallback['requested']} could not be used for the population analysis: "
            f"{fallback['problem']}.\n\nThe population analysis shown is in the AO basis.",
            QMessageBox.Ok, self.main_window)
        box.setModal(False)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.show()

    def _on_population_analysis_error(self, msg):
        self._clear_population_progress()
        target = getattr(self, "_population_target", None) or self.source_details
        if target is not None:
            for key in ("_population_loading", "population_basis", "population_basis_label",
                        "population_basis_note"):
                target.pop(key, None)
        if self._population_thread is not None:
            self._population_thread.deleteLater()
            self._population_thread = None
        self.refresh_metadata()
        self._update_population_overlay()
        QMessageBox.warning(
            self.main_window,
            "Population Analysis",
            "Population analysis could not be computed.\n\n" + msg,
        )

    # ── Bond orders ───────────────────────────────────────────────────────────

    def _bond_order_source(self):
        """
        The wavefunction file the current cube came from, or None. NBO cubes
        name their key file as source_path and the .47 as basis_source_path;
        localized orbitals carry a label as source_path, so the basis source
        comes first.
        """
        details = self.source_details or {}
        for key in ("basis_source_path", "source_path"):
            path = details.get(key)
            if path and os.path.exists(path):
                return path
        return None

    def show_bond_orders_dialog(self):
        path = self._bond_order_source()
        if path is None:
            QMessageBox.information(
                self.main_window, "Bond Indices",
                "Bond indices need the wavefunction file the cube was computed from.\n"
                "Load orbitals from an NBO, fchk, or Molden source first.")
            return
        old = self._bond_order_dialog
        if old is not None and old.source_path == path:
            old.show(); old.raise_(); old.activateWindow()
            return
        method = old.method if old is not None and old.method else "mayer"
        threshold = (old.threshold_spin.value() if old is not None
                     else bond_order_dialog.bond_orders.DEFAULT_THRESHOLD)
        checked_only = old is not None and old.label_checked_only
        if old is not None:
            old.close()
        cube = self.cubes[self.current_cube_index]
        symbols = [self.ELEMENT_DATA.get(int(z), (f"Z{int(z)}",))[0] for z in cube['atoms']]
        overlay_on = bool(self._bond_order_overlay
                          and self._bond_order_overlay["path"] == path)
        dlg = bond_order_dialog.BondOrderDialog(
            symbols, os.path.basename(path), bases=self._bond_order_bases(path),
            on_basis=lambda basis: self._request_bond_orders(path, basis),
            on_overlay=lambda matrix, _method, pairs: self.set_bond_order_overlay(path, matrix, pairs),
            method=method, threshold=threshold, overlay_on=overlay_on,
            label_checked_only=checked_only, parent=self.main_window)
        dlg.source_path = path
        self._bond_order_dialog = dlg
        dlg.show()
        self._request_bond_orders(path, dlg.basis)

    def _bond_order_bases(self, path):
        """
        [(label, basis_path or None)]: the AO basis (the default), for an NBO
        source the atom-centred NBO bases beside it (NAO first), and NAOs
        built from the density, which every source can have.
        """
        bases = [("AO", None)]
        computed = ("NAO (computed)", bond_order_dialog.bond_orders.COMPUTED_NAO)
        if str((self.source_details or {}).get("source_type", "")).lower() != "nbo":
            return bases + [computed]
        import glob
        import nbo_read as _nr
        found = {}
        for key_file in glob.glob(glob.escape(os.path.splitext(path)[0]) + ".*"):
            kind = _nr.get_orbital_type_from_extension(key_file)
            if kind in bond_order_dialog.bond_orders.ATOM_CENTRED_KEY_TYPES:
                found[kind] = key_file
        for kind in ("NAOs", "NHOs", "PNAOs", "PNHOs"):
            if kind in found:
                bases.append((f"{kind[:-1]} ({os.path.basename(found[kind])})", found[kind]))
        return bases + [computed]

    def _request_bond_orders(self, path, basis):
        """Show the indices of path in basis: from the cache, or computed in the background."""
        key = (path, basis)
        if key in self._bond_order_results or key in self._bond_order_errors:
            self._deliver_bond_orders(path, basis)
            return
        self._bond_order_pending = key
        if self._bond_order_thread is not None and self._bond_order_thread.isRunning():
            return                                   # started when the running one ends
        self._start_bond_order_thread(path, basis)

    def _start_bond_order_thread(self, path, basis):
        self._bond_order_status(f"Computing bond indices for {os.path.basename(path)}…")
        thread = bond_order_dialog.BondOrderThread(path, basis, self.main_window)
        thread.finished.connect(lambda result, p=path, b=basis: self._on_bond_orders_ready(p, b, result))
        thread.error.connect(lambda message, p=path, b=basis: self._on_bond_orders_error(p, b, message))
        self._bond_order_thread = thread
        thread.start()

    def _bond_order_status(self, text=None):
        """Show text in the status bar, or clear it; no-op without a main window."""
        if self.main_window is None:
            return
        if text:
            self.main_window.statusBar().showMessage(text)
        else:
            self.main_window.statusBar().clearMessage()

    def _on_bond_orders_ready(self, path, basis, result):
        self._bond_order_results[(path, basis)] = result
        self._bond_order_finished(path, basis)

    def _on_bond_orders_error(self, path, basis, message):
        self._bond_order_errors[(path, basis)] = message
        self._bond_order_finished(path, basis)

    def _bond_order_finished(self, path, basis):
        self._bond_order_thread = None
        self._bond_order_status()
        self._deliver_bond_orders(path, basis)
        pending = self._bond_order_pending
        if pending is not None and pending not in self._bond_order_results \
                and pending not in self._bond_order_errors:
            self._start_bond_order_thread(*pending)
        else:
            self._bond_order_pending = None

    def _deliver_bond_orders(self, path, basis):
        """Hand a finished result to the window, when it still shows that source and basis."""
        dlg = self._bond_order_dialog
        if dlg is None or dlg.source_path != path or dlg.basis != basis:
            return
        if (path, basis) in self._bond_order_errors:
            dlg.set_error(self._bond_order_errors[(path, basis)])
        else:
            dlg.set_result(self._bond_order_results[(path, basis)])

    def set_bond_order_overlay(self, path, matrix, pairs=None):
        """
        Label bonds with matrix (bond orders of the source at path), or None to
        stop. pairs: the 0-based atom pairs to label, or None for every drawn bond.
        """
        self._bond_order_overlay = (None if matrix is None
                                    else {"path": path, "matrix": matrix,
                                          "pairs": None if pairs is None else list(pairs)})
        for a in self.bond_order_actors:
            self.plotter.remove_actor(a)
        self.bond_order_actors = []
        if self.cubes:
            self._add_bond_order_labels()
            self.plotter.render()

    def _drawn_bond_pairs(self, cube):
        """0-based atom index pairs of the bonds drawn for this cube."""
        coords = np.asarray(cube['coordinates'], dtype=float).reshape(-1, 3)
        pairs = []
        for bond in cube['bonds']:
            ends = []
            for c in (bond['c1'], bond['c2']):
                d = np.linalg.norm(coords - np.asarray(c, dtype=float), axis=1)
                k = int(np.argmin(d)) if len(d) else -1
                ends.append(k if k >= 0 and d[k] < 1e-3 else None)
            if None not in ends:
                pairs.append(tuple(ends))
        return pairs

    def _add_bond_order_labels(self):
        """
        Write each bond's order at its midpoint, when the labels are on for this
        source: every drawn bond, or only the pairs chosen in the window.
        """
        overlay = self._bond_order_overlay
        if not overlay or not self.cubes or overlay["path"] != self._bond_order_source():
            return
        cube = self.cubes[self.current_cube_index]
        matrix = overlay["matrix"]
        coords = np.asarray(cube['coordinates'], dtype=float).reshape(-1, 3)
        if len(coords) != matrix.shape[0]:
            return
        pairs = overlay.get("pairs")
        if pairs is None:
            pairs = self._drawn_bond_pairs(cube)
        fg = self._label_color()
        renderer = self.plotter.renderer
        self._bond_label_pairs = []
        for i, j in pairs:
            actor = vtk.vtkBillboardTextActor3D()
            actor.SetInput(f"{matrix[i, j]:.2f}")
            actor.SetPosition(*((coords[i] + coords[j]) / 2))
            tp = actor.GetTextProperty()
            tp.SetFontFamilyToArial()
            tp.SetFontSize(14)
            tp.SetBold(True)
            tp.SetColor(*fg)
            tp.SetBackgroundOpacity(0.0)
            tp.SetJustificationToCentered()
            tp.SetVerticalJustificationToBottom()
            renderer.AddActor(actor)
            self.bond_order_actors.append(actor)
            self._bond_label_pairs.append((i, j))
        # Lift each label off its bond (the tube would otherwise hide it).
        self._update_atom_label_offsets(force=True)
