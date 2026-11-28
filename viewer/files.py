"""
Getting cubes in and out of the viewer.

FilesMixin is one part of MultiCubeVisualizer (ChemInsight3D.py),
which inherits it; its methods use the viewer's state through self.
"""
import numpy as np
import os
from collections import defaultdict
from path_utils import default_dir as _default_dir, remember_dir as _remember_dir
import cube_store
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QLineEdit, QFileDialog,
    QListWidget, QListWidgetItem, QMessageBox, QGroupBox, QFrame, QDialog,
    QDialogButtonBox, QProgressDialog, QAbstractItemView, QTableWidget,
    QTableWidgetItem, QTabWidget
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QBrush
from ui_common import _DialogCenterFilter
from source_details import _recognize_source_type, _source_type_label
from dialogs.orbitals import (
    _FchkOrbitalPickerDialog, _KeyFilePickerDialog, _MoldenOrbitalPickerDialog,
    _OrbitalPickerDialog
)


class _CubeFileLoadThread(QThread):
    """Parse .cube files off the GUI thread; emits (index, path, cube dict or exception)."""
    file_done = pyqtSignal(int, str, object)

    def __init__(self, paths, reader, parent=None):
        super().__init__(parent)
        self.paths, self.reader = list(paths), reader

    def run(self):
        for i, path in enumerate(self.paths):
            try:
                cube = self.reader(path)
            except Exception as e:      # reported by the GUI when the list is rebuilt
                cube = e
            self.file_done.emit(i, path, cube)


class FilesMixin:
    """
    The cube list and its disk-backed store, opening cube and source files,
    computed cubes from the orbital pickers, and saving cube files.
    """

    # ── Cube records and the disk-backed store ────────────────────────────────
    #
    # Every cube in self.cubes is a cube_store.CubeRecord: metadata in memory,
    # grid in self.cube_store (an LRU of resident arrays backed by .npy cache
    # files). Records have a stable 'id', a 'label', an optional 'source_path'
    # and an 'unsaved' flag for computed grids not yet exported by the user.

    def _make_record(self, cube, *, source_path=None, label=None, unsaved=False,
                     source_details=None):
        if isinstance(cube, cube_store.CubeRecord):
            return cube
        return cube_store.CubeRecord(self.cube_store, cube, source_path=source_path,
                                     label=label, unsaved=unsaved,
                                     source_details=source_details)

    def _release_records(self, records):
        """Give the grids of cubes leaving the list back to the store."""
        for record in records:
            if isinstance(record, cube_store.CubeRecord):
                record.release()

    @property
    def _unsaved_cubes(self):
        """{list index: record} for computed cubes the user has not exported yet."""
        return {i: c for i, c in enumerate(self.cubes) if c.get('unsaved')}

    def _cubes_max(self, default=0.1):
        """Largest value over all cubes, from each record's cached statistics (no grid is paged in)."""
        return max((c['data_max'] if 'data_max' in c else float(np.max(c['data']))
                    for c in self.cubes), default=default)

    def _unprotected_computed_cubes(self):
        """Computed cubes that are neither exported nor part of a saved session."""
        return [c for c in self.cubes if c.get('unsaved') and not c.get('session_asset')]

    def _confirm_quit(self):
        """Ask before quitting while computed cubes would be lost. True = quit."""
        dialog = getattr(self, '_scientific_analysis_dialog', None)
        worker = getattr(dialog, '_worker', None)
        if worker is not None and worker.isRunning():
            if self.main_window is not None:
                self.main_window.statusBar().showMessage("An analysis is running. Close after it finishes.")
            return False
        lost = self._unprotected_computed_cubes()
        if not lost or self.main_window is None:
            return True
        answer = QMessageBox.question(
            self.main_window, "Unsaved Computed Cubes",
            f"{len(lost)} computed cube(s) are not saved as .cube files or in a saved "
            "session and will be lost.\n\nQuit anyway?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return answer == QMessageBox.Yes

    def _shutdown_store(self):
        try:
            self.cube_store.close()
        except Exception:
            pass

    # ── Cube list and opening files ───────────────────────────────────────────

    def _prompt_directory(self, parent, title="Select output folder"):
        """Ask for an existing directory; returns "" if cancelled."""
        _qd = QFileDialog(parent, title)
        _qd.setOption(QFileDialog.DontUseNativeDialog)
        _qd.setDirectory(_default_dir())
        _qd.setFileMode(QFileDialog.Directory)
        _qd.setOption(QFileDialog.ShowDirsOnly)
        d = _qd.selectedFiles()[0] if _qd.exec_() else ""
        _remember_dir(d)
        return d

    def _append_cube_to_list(self, fname, cube, marker=None, color=None, *,
                             unsaved=False, source_details=None):
        """
        Append one cube to the viewer and its list widget.

        Signals are blocked around the insert so the row change does not
        trigger a scene rebuild before the caller has finished loading.
        Returns the new index.
        """
        idx = len(self.cube_files)
        is_file = not unsaved and os.path.isfile(fname)
        cube = self._make_record(cube, source_path=os.path.abspath(fname) if is_file else None,
                                 label=os.path.basename(fname) if is_file else fname,
                                 unsaved=unsaved, source_details=source_details)
        self.cube_files.append(fname)
        self.cubes.append(cube)
        if self.cube_list is not None:
            label = os.path.basename(fname) if marker is None else fname + marker
            item = QListWidgetItem(label)
            if color is not None:
                item.setForeground(QBrush(QColor(self._ui_color(color))))
            self.cube_list.blockSignals(True)
            self.cube_list.addItem(item)
            self.cube_list.blockSignals(False)
        return idx

    def _select_cube(self, idx):
        """Focus a cube, going through the list widget when there is one."""
        if self.cube_list is not None:
            self.cube_list.setCurrentRow(idx)
        else:
            self.switch_cube(idx)

    def _replace_cubes_with(self, paths, clear_selection=False, parsed=None):
        """
        Discard the loaded cubes and load *paths* in their place.

        A file that will not parse is reported and skipped rather than
        aborting the rest of the load. `parsed` optionally maps paths to cube
        dicts already read (by the background loader).
        """
        self._release_records(self.cubes)
        self.cube_files = []
        self.cubes = []
        self.current_cube_index = 0
        self._set_source_details(None)
        if self.cube_list is not None:
            self.cube_list.blockSignals(True)
            self.cube_list.clear()
            self.cube_list.blockSignals(False)
        if clear_selection:
            self.clear_selection()

        first_new_idx = None
        for fname in paths:
            fname = os.path.abspath(fname)
            try:
                cube = parsed[fname] if parsed and fname in parsed else self.read_cube(fname)
                if isinstance(cube, Exception):
                    raise cube
            except Exception as e:
                QMessageBox.warning(self.main_window, "Load Error",
                                    f"Could not load:\n{fname}\n\n{e}")
                continue
            idx = self._append_cube_to_list(fname, cube)
            if first_new_idx is None:
                first_new_idx = idx
        if first_new_idx is not None:
            self._select_cube(first_new_idx)

    def open_cube_files_dialog(self):
        """Open a file dialog to select one or more .cube files (replaces current list)."""
        _qd = QFileDialog(self.main_window, "Open Cube Files")
        _qd.setOption(QFileDialog.DontUseNativeDialog)
        _qd.setDirectory(_default_dir())
        _qd.setFileMode(QFileDialog.ExistingFiles)
        _qd.setNameFilter("Cube Files (*.cube);;All Files (*)")
        fnames = _qd.selectedFiles() if _qd.exec_() else []
        _remember_dir(fnames[0] if fnames else "")
        if not fnames:
            return
        self._load_cube_files_in_background(fnames)

    def _load_cube_files_in_background(self, fnames):
        """Parse and cache .cube files off the GUI thread, then replace the list.
        Records already built by the worker are passed on; the GUI thread only
        rebuilds the list and the scene."""
        paths = [os.path.abspath(f) for f in fnames]
        progress = QProgressDialog("Reading cube files…", None, 0, len(paths), self.main_window)
        progress.setWindowTitle("Open Cube Files")
        progress.setMinimumDuration(300)
        progress.setValue(0)
        def read_and_cache(path):     # runs in the worker: parse + write the cache file
            return self._make_record(self.read_cube(path), source_path=path,
                                     label=os.path.basename(path))

        thread = _CubeFileLoadThread(paths, read_and_cache, parent=self.main_window)
        parsed = {}

        def on_file(i, fname, cube):
            parsed[fname] = cube
            progress.setValue(i + 1)

        def on_done():
            progress.close()
            self._replace_cubes_with(paths, clear_selection=True, parsed=parsed)

        thread.file_done.connect(on_file)
        thread.finished.connect(on_done)
        self._cube_load_thread = thread
        thread.start()

    def _populate_source_table(self, table, paths):
        """Fill the source table with one row per path, flagging unknown types."""
        table.setRowCount(0)
        for path in paths:
            kind = _recognize_source_type(path)
            row = table.rowCount()
            table.insertRow(row)
            item_path = QTableWidgetItem(os.path.basename(path))
            item_path.setToolTip(path)
            item_type = QTableWidgetItem(
                _source_type_label(kind) if kind else "Unknown")
            if kind is None:
                item_type.setForeground(QColor(self._ui_color("#f38ba8")))
            table.setItem(row, 0, item_path)
            table.setItem(row, 1, item_type)

    @staticmethod
    def _unsupported_paths_in(table):
        """Paths listed in the source table whose type is not recognised."""
        bad = []
        for row in range(table.rowCount()):
            item_path = table.item(row, 0)
            path = item_path.toolTip() if item_path else None
            if _recognize_source_type(path) is None:
                bad.append(path)
        return bad

    def _build_source_browse_tab(self, dlg):
        """
        The Browse tab: a table of chosen files with the type recognised for
        each.  Returns (tab, table, load_callback_wiring_done).
        """
        tab = QWidget()
        browse_layout = QVBoxLayout(tab)
        label = QLabel(
            "Select one or more supported source files and confirm the recognised "
            "type before loading. Supported files: .cube, .47/.31, .fchk/.fck, .molden.")
        label.setWordWrap(True)
        browse_layout.addWidget(label)

        table = QTableWidget(0, 2)
        table.setHorizontalHeaderLabels(["File", "Recognised Type"])
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.setMinimumHeight(240)
        table.setColumnWidth(0, 350)
        table.setColumnWidth(1, 350)
        browse_layout.addWidget(table)

        btn_row = QHBoxLayout()
        browse_btn = QPushButton("Browse…")
        remove_btn = QPushButton("Remove Selected")
        remove_btn.setEnabled(False)
        load_btn = QPushButton("Load Selected")
        load_btn.setEnabled(False)
        cancel_btn = QPushButton("Cancel")
        btn_row.addWidget(browse_btn)
        btn_row.addWidget(remove_btn)
        btn_row.addStretch()
        btn_row.addWidget(load_btn)
        btn_row.addWidget(cancel_btn)
        browse_layout.addLayout(btn_row)

        def update_buttons():
            has_rows = table.rowCount() > 0
            remove_btn.setEnabled(has_rows and bool(table.selectedItems()))
            load_btn.setEnabled(has_rows)

        def add_paths(paths):
            self._populate_source_table(table, paths)
            update_buttons()

        def browse_files():
            _qd = QFileDialog(self.main_window, "Select Source Files")
            _qd.setOption(QFileDialog.DontUseNativeDialog)
            _qd.setDirectory(_default_dir())
            _qd.setFileMode(QFileDialog.ExistingFiles)
            _qd.setNameFilter(
                "Supported Source Files (*.cube *.47 *.31 *.fchk *.fck *.molden);;"
                "Cube Files (*.cube);;NBO Basis Files (*.47 *.31);;"
                "Gaussian Checkpoint Files (*.fchk *.fck);;Molden Files (*.molden);;All Files (*)"
            )
            paths = _qd.selectedFiles() if _qd.exec_() else []
            if paths:
                _remember_dir(paths[0])
                add_paths(paths)

        def remove_selected():
            for row in sorted({item.row() for item in table.selectedItems()},
                              reverse=True):
                table.removeRow(row)
            update_buttons()

        def accept_load():
            if table.rowCount() == 0:
                return
            bad_rows = self._unsupported_paths_in(table)
            if bad_rows:
                QMessageBox.warning(
                    dlg, "Unsupported Files",
                    "The following files are not supported:\n" + "\n".join(bad_rows)
                )
                return
            dlg.accept()

        browse_btn.clicked.connect(browse_files)
        remove_btn.clicked.connect(remove_selected)
        load_btn.clicked.connect(accept_load)
        cancel_btn.clicked.connect(dlg.reject)
        table.itemSelectionChanged.connect(update_buttons)
        return tab, table

    def _build_source_recent_tab(self, dlg):
        """The Recent tab: previously opened sources, loadable or removable."""
        tab = QWidget()
        recent_layout = QVBoxLayout(tab)
        recent_layout.addWidget(QLabel("Select recent files to load."))

        recent_list = QListWidget()
        recent_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        recent_list.setMinimumHeight(240)
        recent_layout.addWidget(recent_list)

        recent_btn_row = QHBoxLayout()
        load_recent_btn = QPushButton("Load Selected")
        remove_recent_btn = QPushButton("Remove Selected")
        clear_recent_btn = QPushButton("Clear All")
        recent_btn_row.addWidget(load_recent_btn)
        recent_btn_row.addWidget(remove_recent_btn)
        recent_btn_row.addWidget(clear_recent_btn)
        recent_layout.addLayout(recent_btn_row)

        for path in self.recent_files:
            item = QListWidgetItem(os.path.basename(path))
            item.setToolTip(path)
            recent_list.addItem(item)

        def load_recent():
            selected_items = recent_list.selectedItems()
            if not selected_items:
                return
            paths = [item.toolTip() for item in selected_items]
            dlg.accept()
            self._load_source_files(paths)

        def remove_recent():
            for item in recent_list.selectedItems():
                path = item.toolTip()
                if path in self.recent_files:
                    self.recent_files.remove(path)
                recent_list.takeItem(recent_list.row(item))

        def clear_recent():
            self.recent_files.clear()
            recent_list.clear()

        load_recent_btn.clicked.connect(load_recent)
        remove_recent_btn.clicked.connect(remove_recent)
        clear_recent_btn.clicked.connect(clear_recent)
        return tab

    def open_source_files_dialog(self):
        """Open supported source files and recognise their type in one table."""
        dlg = QDialog(self.main_window)
        dlg.setWindowTitle("Open Source Files")
        dlg.setMinimumWidth(700)
        layout = QVBoxLayout(dlg)

        tabs = QTabWidget()
        layout.addWidget(tabs)
        browse_tab, table = self._build_source_browse_tab(dlg)
        tabs.addTab(browse_tab, "Browse")
        tabs.addTab(self._build_source_recent_tab(dlg), "Recent")

        if dlg.exec_() != QDialog.Accepted:
            return

        # Only load from browse tab if accepted; the Recent tab loads directly
        # from its own button and accepts the dialog afterwards.
        if tabs.currentIndex() == 0 and table.rowCount() > 0:
            paths = [table.item(r, 0).toolTip() for r in range(table.rowCount())]
            self._load_source_files(paths)

    def _open_source_picker(self, path, kind, key_path=None):
        """Run the orbital picker that matches this source format."""
        if kind == "nbo" and key_path is not None:
            dlg = _OrbitalPickerDialog(path, key_path, self.main_window)
        elif kind == "nbo":
            dlg = _KeyFilePickerDialog(path, self.main_window)
        elif kind == "fchk":
            dlg = _FchkOrbitalPickerDialog(path, self.main_window)
        else:
            dlg = _MoldenOrbitalPickerDialog(path, self.main_window)
        dlg.cubes_ready.connect(self._load_computed_cubes)
        _DialogCenterFilter.center(dlg)
        dlg.exec_()

    def _load_startup_source(self, path, kind, key_path=None):
        """Open command-line sources through the same readers as the GUI."""
        try:
            self._open_source_picker(path, kind, key_path)
            self._remember_recent([path])
        except Exception as exc:
            QMessageBox.warning(self.main_window, "Load Error",
                                f"Could not load:\n{path}\n\n{exc}")

    def _remember_recent(self, paths):
        """Push *paths* onto the recent list, newest first, capped at ten."""
        for path in paths:
            if path not in self.recent_files:
                self.recent_files.insert(0, path)
        self.recent_files = self.recent_files[:10]

    def _load_source_files(self, paths):
        sources = defaultdict(list)
        unknown = []
        for path in paths:
            kind = _recognize_source_type(path)
            if kind is None:
                unknown.append(path)
            else:
                sources[kind].append(path)

        if unknown:
            QMessageBox.warning(
                self.main_window, "Unsupported File Type",
                "Cannot load these files:\n" + "\n".join(unknown)
            )
            return

        # Load cube files first
        if sources.get("cube"):
            self._replace_cubes_with(sources["cube"])

        # Load a single structural source file if requested
        special = (sources.get("nbo", []) + sources.get("fchk", [])
                   + sources.get("molden", []))
        if len(special) > 1:
            QMessageBox.information(
                self.main_window, "Multiple Source Files",
                "Please open one NBO/fchk/molden source file at a time. "
                "You can still select multiple cube files together."
            )
            return
        if special:
            self._open_source_picker(special[0], _recognize_source_type(special[0]))

        self._remember_recent(paths)

    # ── Computed cubes from the orbital pickers ───────────────────────────────

    def open_basis_file_dialog(self):
        """Entry point: pick a .47 or .31 basis file, then show matching key files."""
        _qd = QFileDialog(self.main_window, "Open Basis Set File")
        _qd.setOption(QFileDialog.DontUseNativeDialog)
        _qd.setDirectory(_default_dir())
        _qd.setFileMode(QFileDialog.ExistingFile)
        _qd.setNameFilter("NBO Basis Files (*.47 *.31);;All Files (*)")
        fname = _qd.selectedFiles()[0] if _qd.exec_() else ""
        _remember_dir(fname)
        if not fname:
            return
        dlg = _KeyFilePickerDialog(fname, self.main_window)
        dlg.cubes_ready.connect(self._load_computed_cubes)
        _DialogCenterFilter.center(dlg)
        dlg.exec_()

    def open_fchk_file_dialog(self):
        """Entry point: pick a .fchk file, then show orbital picker."""
        _qd = QFileDialog(self.main_window, "Open Gaussian Checkpoint File")
        _qd.setOption(QFileDialog.DontUseNativeDialog)
        _qd.setDirectory(_default_dir())
        _qd.setFileMode(QFileDialog.ExistingFile)
        _qd.setNameFilter(
            "Gaussian Checkpoint Files (*.fchk *.fck);;All Files (*)")
        fname = _qd.selectedFiles()[0] if _qd.exec_() else ""
        _remember_dir(fname)
        if not fname:
            return
        dlg = _FchkOrbitalPickerDialog(fname, self.main_window)
        dlg.cubes_ready.connect(self._load_computed_cubes)
        dlg.exec_()

    def open_molden_file_dialog(self):
        """Entry point: pick a .molden file, then show orbital picker."""
        _qd = QFileDialog(self.main_window, "Open Molden File")
        _qd.setOption(QFileDialog.DontUseNativeDialog)
        _qd.setDirectory(_default_dir())
        _qd.setFileMode(QFileDialog.ExistingFile)
        _qd.setNameFilter("Molden Files (*.molden);;All Files (*)")
        fname = _qd.selectedFiles()[0] if _qd.exec_() else ""
        _remember_dir(fname)
        if not fname:
            return
        dlg = _MoldenOrbitalPickerDialog(fname, self.main_window)
        dlg.cubes_ready.connect(self._load_computed_cubes)
        dlg.exec_()

    def _clear_computed_cubes(self):
        """
        Remove every unsaved computed cube (only when the user chose to
        replace them). Indices go highest-first so earlier ones stay valid,
        with list signals blocked so no intermediate scene is rebuilt.
        """
        doomed = sorted(self._unsaved_cubes, reverse=True)
        if self.cube_list is not None:
            self.cube_list.blockSignals(True)
        for idx in doomed:
            self._release_records([self.cubes[idx]])
            del self.cubes[idx]
            del self.cube_files[idx]
            if self.cube_list is not None and self.cube_list.item(idx) is not None:
                self.cube_list.takeItem(idx)
        if self.cube_list is not None:
            self.cube_list.blockSignals(False)
        if self.cube_list is not None and self.cube_list.count() > 0:
            self.current_cube_index = max(0, self.cube_list.count() - 1)
            self.cube_list.setCurrentRow(self.current_cube_index)
        elif not self.cubes:
            self.current_cube_index = 0

    def _keep_previous_results(self):
        """
        A new computation finished while unsaved computed cubes are listed:
        keep them (default) or replace them. Never decided silently against
        the user: without a window (scripts, tests) they are kept.
        """
        if not self._unsaved_cubes or self.main_window is None:
            return True
        box = QMessageBox(self.main_window)
        box.setWindowTitle("Previous Results")
        box.setText(f"{len(self._unsaved_cubes)} computed cube(s) from earlier are not saved.")
        box.setInformativeText("Keep them in the list, or replace them with the new results?")
        keep = box.addButton("Keep", QMessageBox.AcceptRole)
        box.addButton("Replace", QMessageBox.DestructiveRole)
        box.setDefaultButton(keep)
        box.exec_()
        return box.clickedButton() is keep

    def _apply_result_hints(self, results, first_new_idx):
        """
        Display hints that compute results may carry for the cubes just added:
        'isovalue_hint' pins the cube's own isovalue and 'surface_map_hint'
        colours its surface by another new cube, found by label.
        """
        if first_new_idx is None:
            return
        new = range(first_new_idx, len(self.cubes))
        by_label = {self.cubes[i].get('label'): i for i in new}
        for r in results:
            idx = by_label.get(r.get('label'))
            if idx is None:
                continue
            if r.get('isovalue_hint') is not None:
                self.cubes[idx]['isovalue'] = float(r['isovalue_hint'])
            hint = r.get('surface_map_hint')
            if hint and hint.get('source_label') in by_label:
                self.cubes[idx]['surface_map'] = {
                    'source': self.cubes[by_label[hint['source_label']]]['id'],
                    'cmap': hint.get('cmap', 'RdBu'), 'clim': hint.get('clim'),
                    'title': hint.get('title')}

    def _load_computed_cubes(self, results):
        """
        Receive in-memory result dicts from a compute thread and add them to
        the list as unsaved cubes. Each grid moves to the disk-backed store;
        the result dicts (and their arrays) are not kept, so a computed grid
        is in RAM only while it is among the recently used ones.
        """
        if results and not self._keep_previous_results():
            self._clear_computed_cubes()

        first_new_idx = None
        for r in results:
            try:
                cube = self._result_to_cube(r)
                idx = self._append_cube_to_list(
                    r['label'], cube, marker="  ●", color="#a6e3a1",
                    unsaved=True, source_details=r.get("source_details"))
                if first_new_idx is None:
                    first_new_idx = idx
            except Exception as e:
                import traceback
                QMessageBox.warning(
                    self.main_window, "Load Error",
                    f"Could not load orbital grid for {r.get('label','?')}:\n{e}\n\n"
                    + traceback.format_exc())

        self._apply_result_hints(results, first_new_idx)

        if first_new_idx is not None:
            # Set explicitly: selecting a row that is already current emits nothing.
            self._set_source_details(self.cubes[first_new_idx].get('source_details'))
            self._select_cube(first_new_idx)

    def _result_to_cube(self, r):
        """Convert a compute_cube_data result dict to a read_cube-style dict."""
        from itertools import combinations
        atom_info  = r['atom_info']
        bohr_const = r['bohr_const']
        atoms      = np.array([int(round(float(a[0]))) for a in atom_info])
        # Coordinates in the cube dict are in bohr (cube file convention)
        coords     = np.array([[float(a[1])/bohr_const,
                                float(a[2])/bohr_const,
                                float(a[3])/bohr_const] for a in atom_info])
        coord_lines = [[int(round(float(a[0]))),
                        float(a[1])/bohr_const,
                        float(a[2])/bohr_const,
                        float(a[3])/bohr_const] for a in atom_info]
        bonds = self._detect_bonds(coord_lines, unit_bohr=True)
        return dict(
            origin     = r['origin'],
            spacing    = tuple(r['spacing']),
            dimensions = (r['nx'], r['ny'], r['nz']),
            atoms      = atoms,
            coordinates= coords,
            data       = r['grid'],
            bonds      = bonds,
            unit_bohr  = True,
            iso_weight = r.get('iso_weight'),
        )

    # ── Saving cube files ─────────────────────────────────────────────────────

    def _write_cube(self, cube, fname, comment="Generated by CubeVisualizer"):
        """Write a cube dict back to a Gaussian .cube file."""
        nx, ny, nz = cube['dimensions']
        ox, oy, oz = cube['origin']
        dx, dy, dz = cube['spacing']
        sign = 1 if cube['unit_bohr'] else -1
        with open(fname, 'w') as f:
            f.write(f" {comment}\n Generated\n")
            f.write(f" {len(cube['atoms']):5d}  {ox:12.6f}  {oy:12.6f}  {oz:12.6f}\n")
            f.write(f" {sign*nx:5d}  {dx:12.6f}   0.000000   0.000000\n")
            f.write(f" {sign*ny:5d}   0.000000  {dy:12.6f}   0.000000\n")
            f.write(f" {sign*nz:5d}   0.000000   0.000000  {dz:12.6f}\n")
            for an, pos in zip(cube['atoms'], cube['coordinates']):
                f.write(f" {an:5d}   0.000000  {pos[0]:12.6f}  {pos[1]:12.6f}  {pos[2]:12.6f}\n")
            # Cube files list values with x slowest and z fastest: C order of
            # the (nx, ny, nz) grid. (Fortran order, used before, wrote the
            # grid transposed, so saved results reopened scrambled.)
            flat = np.asarray(cube['data']).ravel(order='C')
            rows = len(flat) // 6
            if rows:
                np.savetxt(f, flat[:rows * 6].reshape(rows, 6), fmt="  %12.5e", delimiter="")
            if len(flat) % 6:
                np.savetxt(f, flat[rows * 6:].reshape(1, -1), fmt="  %12.5e", delimiter="")

    _SAVE_CUBES_STYLE = (
        "QDialog{background:#1e1e2e;color:#cdd6f4;}"
        "QLabel{color:#cdd6f4;}"
        "QGroupBox{color:#89b4fa;border:1px solid #313244;border-radius:4px;"
        "          margin-top:6px;padding-top:8px;}"
        "QGroupBox::title{subcontrol-origin:margin;left:8px;color:#89b4fa;}"
        "QListWidget{background:#181825;border:1px solid #313244;color:#cdd6f4;font-size:10pt;}"
        "QListWidget::item{padding:5px 4px;border-bottom:1px solid #313244;}"
        "QListWidget::item:selected{background:#89b4fa;color:#1e1e2e;font-weight:bold;}"
        "QPushButton{background:#313244;color:#cdd6f4;border:1px solid #45475a;"
        "            border-radius:4px;padding:5px 12px;}"
        "QPushButton:hover{background:#45475a;}"
        "QLineEdit{background:#313244;color:#cdd6f4;border:1px solid #45475a;"
        "          border-radius:3px;padding:2px;}"
    )

    @staticmethod
    def _row_for_cube(lw, cube_idx):
        """The list row holding *cube_idx*, or None."""
        for row in range(lw.count()):
            if lw.item(row).data(Qt.UserRole) == cube_idx:
                return row
        return None

    def _build_save_cubes_dialog(self, unsaved):
        """
        The save-cubes dialog.  Returns (dlg, list_widget, folder_edit, status,
        button_box).
        """
        dlg = QDialog(self.main_window)
        dlg.setWindowTitle("Save Cube Files")
        dlg.setMinimumWidth(480)
        dlg.setStyleSheet(self._SAVE_CUBES_STYLE)
        lay = QVBoxLayout(dlg)
        lay.setSpacing(8)

        note = QLabel(
            "Select which orbitals to save.  "
            "<span style='color:#a6e3a1'>Green ●</span> = in-memory (not yet on disk).")
        note.setWordWrap(True)
        lay.addWidget(note)

        grp = QGroupBox("Loaded cubes")
        glay = QVBoxLayout(grp)

        sel_row = QHBoxLayout()
        all_b = QPushButton("Select All")
        none_b = QPushButton("Select None")
        uns_b = QPushButton("Select Unsaved")
        sel_row.addWidget(all_b)
        sel_row.addWidget(none_b)
        sel_row.addWidget(uns_b)
        sel_row.addStretch()
        glay.addLayout(sel_row)

        lw = QListWidget()
        lw.setSelectionMode(QAbstractItemView.MultiSelection)
        for i, fname in enumerate(self.cube_files):
            label = os.path.basename(fname)
            if i in unsaved:
                item = QListWidgetItem(label + "  ●  (in memory)")
                item.setForeground(QBrush(QColor(self._ui_color("#a6e3a1"))))
            else:
                item = QListWidgetItem(label)
            item.setData(Qt.UserRole, i)
            lw.addItem(item)
        glay.addWidget(lw)
        lay.addWidget(grp)

        all_b.clicked.connect(lw.selectAll)
        none_b.clicked.connect(lw.clearSelection)

        def sel_unsaved():
            lw.clearSelection()
            for row in range(lw.count()):
                if lw.item(row).data(Qt.UserRole) in unsaved:
                    lw.item(row).setSelected(True)

        uns_b.clicked.connect(sel_unsaved)

        fgrp = QGroupBox("Output folder")
        flay = QHBoxLayout(fgrp)
        folder_edit = QLineEdit(_default_dir())
        browse_btn = QPushButton("Browse…")

        def browse():
            d = self._prompt_directory(dlg)
            if d:
                folder_edit.setText(d)

        browse_btn.clicked.connect(browse)
        flay.addWidget(folder_edit)
        flay.addWidget(browse_btn)
        lay.addWidget(fgrp)

        status = QLabel("")
        status.setStyleSheet("color:#a6adc8;font-size:9pt;")
        lay.addWidget(status)

        btns = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Close)
        btns.button(QDialogButtonBox.Save).setText("Save Selected")
        lay.addWidget(btns)
        return dlg, lw, folder_edit, status, btns

    def _mark_cube_saved(self, lw, cube_idx, base, out_path):
        """Move a cube from "in memory" to "on disk" in both lists."""
        row = self._row_for_cube(lw, cube_idx)
        if row is not None:
            item = lw.item(row)
            item.setText(base)
            item.setData(Qt.ForegroundRole, None)          # back to the list's text colour
        self.cube_files[cube_idx] = out_path
        record = self.cubes[cube_idx]
        record['unsaved'] = False
        record['source_path'] = os.path.abspath(out_path)
        record['label'] = base
        if self.cube_list is not None and self.cube_list.item(cube_idx) is not None:
            self.cube_list.blockSignals(True)
            self.cube_list.item(cube_idx).setText(base)
            self.cube_list.item(cube_idx).setData(Qt.ForegroundRole, None)
            self.cube_list.blockSignals(False)

    def _save_one_cube(self, cube_idx, folder, unsaved, lw):
        """
        Write one cube to *folder*.

        An unsaved computed cube is written from its cached grid; one already
        on disk is copied.  Returns an error string, or None on success.
        """
        import shutil

        fname = self.cube_files[cube_idx]
        # Derive a safe filename (strip unsaved marker if present)
        base = os.path.basename(fname).rstrip(" ●").rstrip()
        if not base.lower().endswith('.cube'):
            base += '.cube'
        out_path = os.path.join(folder, base)

        try:
            if cube_idx in unsaved:
                # Written from the cached grid (paged in only for the write).
                self._write_cube(self.cubes[cube_idx], out_path,
                                 comment=f"ChemInsight3D: {self.cube_files[cube_idx]}")
                del unsaved[cube_idx]
                self._mark_cube_saved(lw, cube_idx, base, out_path)
            else:
                shutil.copy2(fname, out_path)
        except Exception as e:
            return f"{base}: {e}"
        return None

    def save_cube_files_dialog(self):
        """
        Show a dialog listing all currently loaded cubes.  The user can select
        which ones to save and choose an output folder.  In-memory cubes that
        were never saved are highlighted.
        """
        if not self.cubes:
            QMessageBox.information(self.main_window, "Save Cubes",
                                    "No cube data is loaded yet.")
            return

        unsaved = getattr(self, '_unsaved_cubes', {})
        dlg, lw, folder_edit, status, btns = self._build_save_cubes_dialog(unsaved)
        btns.rejected.connect(dlg.reject)

        def do_save():
            selected_rows = [lw.item(r).data(Qt.UserRole)
                             for r in range(lw.count()) if lw.item(r).isSelected()]
            if not selected_rows:
                QMessageBox.warning(dlg, "Nothing selected",
                                    "Please select at least one cube to save.")
                return
            folder = folder_edit.text().strip()
            if not os.path.isdir(folder):
                QMessageBox.warning(dlg, "Bad folder",
                                    "The output folder does not exist.")
                return

            errors = []
            for cube_idx in selected_rows:
                error = self._save_one_cube(cube_idx, folder, unsaved, lw)
                if error:
                    errors.append(error)
            saved_count = len(selected_rows) - len(errors)

            msg = f"Saved {saved_count} file(s) to:\n{folder}"
            if errors:
                msg += "\n\nErrors:\n" + "\n".join(errors)
            status.setText(f"✓ {saved_count} saved")
            QMessageBox.information(dlg, "Save Complete", msg)

        btns.accepted.connect(do_save)
        dlg.exec_()

    # ── Files panel ───────────────────────────────────────────────────────────

    def _build_files_content(self, parent):
        lay = QVBoxLayout(parent); lay.setContentsMargins(14,12,14,14); lay.setSpacing(10)
        open_btn  = QPushButton("📂  Open / Compute Source File…")
        self._connect_dropdown_action(open_btn, self.open_source_files_dialog)
        save_btn  = QPushButton("💾  Save Cube Files…")
        self._connect_dropdown_action(save_btn, self.save_cube_files_dialog)
        ses_save  = QPushButton("🗒  Save Session…")
        self._connect_dropdown_action(ses_save, self.save_session)
        ses_load  = QPushButton("📖  Load Session…")
        self._connect_dropdown_action(ses_load, self.load_session)
        quit_btn  = QPushButton("✖  Close Program")
        self._connect_dropdown_action(quit_btn, self.main_window.close)
        for b in [open_btn, save_btn,
                  self._separator(), ses_save, ses_load,
                  self._separator(), quit_btn]:
            if isinstance(b, QFrame): lay.addWidget(b)
            else:
                b.setMinimumHeight(32)
                b.setStyleSheet("text-align:left; padding-left:8px;")
                lay.addWidget(b)
