"""
Saving and restoring sessions.

SessionMixin is one part of MultiCubeVisualizer (ChemInsight3D.py),
which inherits it; its methods use the viewer's state through self.
"""
import numpy as np
import os
import json
from path_utils import default_dir as _default_dir, remember_dir as _remember_dir
from rendering import camera as camera_utils
from rendering import appearance as appearance
import cube_store
from rendering import style as rendering_style
from analysis import isosurface_fraction as isosurface_fraction
from PyQt5.QtWidgets import QFileDialog, QListWidgetItem, QMessageBox
from PyQt5.QtGui import QColor, QBrush


class SessionMixin:
    """
    A session is a JSON file with the cube list, per-cube settings, appearance,
    lighting and camera, plus durable copies of computed cubes.
    """

    # ── Per-cube settings ─────────────────────────────────────────────────────

    def _cube_settings_for_session(self):
        """Per-cube isovalue, surface colouring, and contour colours."""
        ids = {rec.get('id'): i for i, rec in enumerate(self.cubes)}
        out = []
        for rec in self.cubes:
            entry = {}
            if rec.get('isovalue') is not None:
                entry['isovalue'] = float(rec['isovalue'])
            colors = rec.get('contour_colors', {})
            entry['contour_colors'] = {
                'positive_rgb': list(colors.get('positive_rgb', self._base_lobe_pos_color)),
                'negative_rgb': list(colors.get('negative_rgb', self._base_lobe_neg_color)),
            }
            smap = rec.get('surface_map')
            if smap and smap.get('source') in ids:
                entry['surface_map'] = {'source_index': ids[smap['source']], 'cmap': smap.get('cmap'),
                                        'clim': smap.get('clim'), 'title': smap.get('title')}
            out.append(entry)
        return out

    def _restore_cube_settings(self, saved):
        if not isinstance(saved, list):
            return
        for rec, entry in zip(self.cubes, saved):
            if not isinstance(entry, dict):
                continue
            try:
                if entry.get('isovalue') is not None:
                    rec['isovalue'] = float(entry['isovalue'])
                colors = entry.get('contour_colors')
                if isinstance(colors, dict):
                    positive = appearance._rgb(colors.get('positive_rgb'))
                    negative = appearance._rgb(colors.get('negative_rgb'))
                    if positive is not None and negative is not None:
                        rec['contour_colors'] = {
                            'positive_rgb': positive,
                            'negative_rgb': negative,
                        }
                smap = entry.get('surface_map')
                if isinstance(smap, dict) and 0 <= int(smap.get('source_index', -1)) < len(self.cubes):
                    clim = smap.get('clim')
                    rec['surface_map'] = {
                        'source': self.cubes[int(smap['source_index'])]['id'],
                        'cmap': smap.get('cmap') or 'jet',
                        'clim': [float(clim[0]), float(clim[1])] if clim else None,
                        'title': smap.get('title')}
            except (TypeError, ValueError, KeyError, IndexError):
                continue

    # ── Session assets: the cube list with durable copies ─────────────────────

    @staticmethod
    def _json_safe(value):
        """source_details and cube metadata as plain JSON types."""
        if isinstance(value, dict):
            return {str(k): SessionMixin._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [SessionMixin._json_safe(v) for v in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return value

    def _session_cube_entries(self, session_path):
        """
        One entry per cube, in list order. Cubes backed by an existing .cube
        file are stored by path. Computed (or no longer findable) cubes are
        written as .npy grids into <session name>_assets/ beside the JSON and
        stored by relative path with their metadata, so they come back
        without recomputing. Grid files from earlier saves that are no longer
        used are left alone here; _prune_session_assets removes them once the
        new JSON has replaced the old one.
        """
        session_dir = os.path.dirname(os.path.abspath(session_path))
        assets_name = os.path.splitext(os.path.basename(session_path))[0] + "_assets"
        assets_dir = os.path.join(session_dir, assets_name)
        entries = []
        for i, rec in enumerate(self.cubes):
            label = rec.get('label') or os.path.basename(self.cube_files[i])
            path = rec.get('source_path')
            if path and not rec.get('unsaved') and os.path.isfile(path):
                entries.append({"kind": "file", "path": os.path.abspath(path), "label": label,
                                "iso_weight": rec.get('iso_weight')})
                continue
            os.makedirs(assets_dir, exist_ok=True)
            grid_name = f"{rec['id']}.npy"
            dest = os.path.join(assets_dir, grid_name)
            src = self.cube_store.path(rec['grid_id'])
            if os.path.abspath(src) != os.path.abspath(dest):
                self.cube_store.export_grid(rec['grid_id'], dest)
            meta = {k: rec.get(k) for k in ('origin', 'spacing', 'dimensions', 'atoms', 'coordinates',
                                            'bonds', 'unit_bohr', 'data_min', 'data_max',
                                            'source_details')}
            entries.append({"kind": "grid", "grid": f"{assets_name}/{grid_name}", "label": label,
                            "unsaved": bool(rec.get('unsaved')), "id": rec['id'],
                            "iso_weight": rec.get('iso_weight'),
                            "meta": self._json_safe(meta)})
        return entries

    @staticmethod
    def _prune_session_assets(session_path, entries):
        """
        Remove grid files in the session's assets folder that *entries* no
        longer reference. Called only after the JSON naming *entries* is in
        place, so a failed save never leaves the previous JSON pointing at
        deleted grids.
        """
        session_dir = os.path.dirname(os.path.abspath(session_path))
        assets_name = os.path.splitext(os.path.basename(session_path))[0] + "_assets"
        assets_dir = os.path.join(session_dir, assets_name)
        if not os.path.isdir(assets_dir):
            return
        used = {os.path.basename(e['grid']) for e in entries if e['kind'] == 'grid'}
        for name in os.listdir(assets_dir):
            if name.endswith(".npy") and name not in used and len(name) == 36:
                try:
                    os.remove(os.path.join(assets_dir, name))
                except OSError:
                    pass

    def _write_session(self, path):
        """
        Write the session JSON (and its grid assets). Raises on failure, in
        which case the previous session file and its assets are left intact.
        """
        entries = self._session_cube_entries(path)
        cam = self.plotter.renderer.GetActiveCamera()
        state = {
            'session_version': 2,
            'cubes':           entries,
            # Older readers (v1.0.0) only know file paths:
            'cube_files':      [e['path'] for e in entries if e['kind'] == 'file'],
            'current_index':   self.current_cube_index,
            'isovalue':        self.current_isovalue,
            'cube_settings':   self._cube_settings_for_session(),
            'analysis_fragments': getattr(self, '_analysis_fragment_text', ''),
            **appearance.legacy_session_keys(self._appearance_settings()),   # read by v1.0.0
            'appearance':      appearance.appearance_to_session(self._appearance_settings()),
            'render_style':    self.render_style.to_dict(),
            'camera': camera_utils.camera_state_to_session(
                camera_utils.capture_camera_state(cam)),
        }
        tmp = f"{path}.tmp"
        try:
            with open(tmp, 'w') as f:
                json.dump(state, f, indent=2)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        self._prune_session_assets(path, entries)
        session_dir = os.path.dirname(os.path.abspath(path))
        for rec, entry in zip(self.cubes, entries):
            if entry['kind'] == 'grid':
                rec['session_asset'] = os.path.join(session_dir, entry['grid'])

    def _restore_session_entries(self, session_path, entries):
        """
        Rebuild the cube list from a version-2 session. Returns the labels of
        entries that could not be restored (missing or unreadable).
        """
        session_dir = os.path.dirname(os.path.abspath(session_path))
        self._release_records(self.cubes)
        self.cube_files, self.cubes = [], []
        self.current_cube_index = 0
        self._set_source_details(None)
        if self.cube_list is not None:
            self.cube_list.blockSignals(True)
            self.cube_list.clear()
        problems = []
        for entry in entries if isinstance(entries, list) else []:
            label = str(entry.get('label', '?')) if isinstance(entry, dict) else '?'
            try:
                if entry.get('kind') == 'file':
                    path = entry['path']
                    record = self._make_record(self.read_cube(path), source_path=path,
                                               label=os.path.basename(path))
                    shown = path
                elif entry.get('kind') == 'grid':
                    grid_path = os.path.join(session_dir, entry['grid'])
                    record = self._record_from_asset(grid_path, entry)
                    shown = label
                else:
                    raise ValueError("unknown entry")
            except Exception as e:
                problems.append(f"{label}: {e}")
                continue
            if 'iso_weight' in entry:             # sessions before this field keep the guess
                weight = entry['iso_weight']
                record['iso_weight'] = weight if weight in isosurface_fraction.WEIGHTS else None
            self.cubes.append(record)
            self.cube_files.append(shown)
            if self.cube_list is not None:
                item = QListWidgetItem(label + ("  ●" if record.get('unsaved') else ""))
                if record.get('unsaved'):
                    item.setForeground(QBrush(QColor(self._ui_color("#a6e3a1"))))
                self.cube_list.addItem(item)
        if self.cube_list is not None:
            self.cube_list.blockSignals(False)
        return problems

    def _record_from_asset(self, grid_path, entry):
        """A cube record over a session's .npy grid (memory-mapped, never deleted)."""
        meta = entry.get('meta') or {}
        grid_id = self.cube_store.add_external(grid_path)
        dims = tuple(int(n) for n in meta['dimensions'])
        if tuple(self.cube_store.get(grid_id).shape) != dims:
            self.cube_store.release(grid_id)
            raise ValueError(f"grid shape does not match its metadata ({grid_path})")
        cube = dict(origin=np.asarray(meta['origin'], dtype=float),
                    spacing=tuple(float(x) for x in meta['spacing']), dimensions=dims,
                    atoms=np.asarray(meta['atoms'], dtype=int),
                    coordinates=np.asarray(meta['coordinates'], dtype=float).reshape(-1, 3),
                    bonds=[{**b, 'c1': tuple(b['c1']), 'c2': tuple(b['c2'])}
                           for b in meta.get('bonds') or []],
                    unit_bohr=bool(meta['unit_bohr']),
                    data_min=meta.get('data_min'), data_max=meta.get('data_max'),
                    id=entry.get('id'))
        record = cube_store.CubeRecord(self.cube_store, cube, label=entry.get('label'),
                                       unsaved=entry.get('unsaved', True),
                                       source_details=meta.get('source_details'),
                                       grid_id=grid_id)
        record['session_asset'] = grid_path
        return record

    # ── Save and load ─────────────────────────────────────────────────────────

    def save_session(self):
        _qd = QFileDialog(self.main_window, "Save Session")
        _qd.setOption(QFileDialog.DontUseNativeDialog)
        _qd.setDirectory(_default_dir())
        _qd.setAcceptMode(QFileDialog.AcceptSave)
        _qd.setFileMode(QFileDialog.AnyFile)
        _qd.selectFile("session.json")
        _qd.setNameFilter("Session Files (*.json)")
        fname = _qd.selectedFiles()[0] if _qd.exec_() else ""
        _remember_dir(fname)
        if not fname: return
        try:
            self._write_session(fname)
            QMessageBox.information(self.main_window, "Session Saved",
                                    f"Session saved to:\n{fname}")
        except Exception as e:
            QMessageBox.critical(self.main_window, "Save Error", str(e))

    def _restore_session_cubes(self, valid):
        """
        Reload a session's cube files.

        Unlike the interactive loaders this stays silent on a file that will
        not parse -- the session has already reported anything missing.
        """
        self._release_records(self.cubes)
        self.cube_files = []
        self.cubes = []
        self.current_cube_index = 0
        self._set_source_details(None)
        if self.cube_list is not None:
            self.cube_list.blockSignals(True)
            self.cube_list.clear()
        for f in valid:
            try:
                self.cubes.append(self._make_record(self.read_cube(f), source_path=os.path.abspath(f),
                                                    label=os.path.basename(f)))
                self.cube_files.append(f)
                if self.cube_list is not None:
                    self.cube_list.addItem(QListWidgetItem(os.path.basename(f)))
            except Exception:
                pass
        if self.cube_list is not None:
            self.cube_list.blockSignals(False)

    def _apply_session_settings(self, state):
        """
        Restore the isovalue, the appearance (versioned block, or the flat
        keys of older sessions) and the render style. Appearance widgets are
        synced; the scene itself is rebuilt by the caller.
        """
        fragments = state.get('analysis_fragments', '')
        self._analysis_fragment_text = fragments if isinstance(fragments, str) else ''
        self.current_isovalue = state.get('isovalue', 0.03)
        self._apply_appearance_settings(appearance.appearance_from_session(state), rebuild=False)
        self._set_render_style(self._session_render_style(state))

    @staticmethod
    def _session_render_style(state):
        """
        The render style a session asks for. Sessions from v1.0.0 have no
        'render_style' block and get the default, which is how they rendered
        then. Their 'ssao' flag is ignored: ambient occlusion was removed.
        """
        return rendering_style.RenderStyle.from_dict(state.get('render_style'))

    def _apply_session_camera(self, cam_state):
        """
        Restore a session's saved camera.

        - Current sessions: the full state, zoom and projection included.
        - v1.0.0 sessions saved no zoom: the saved orientation is kept and the
          zoom is refit to the molecule, instead of keeping whatever zoom the
          viewer happened to have before loading.
        - No camera block: the view is left as it is (as before).
        - A malformed block is ignored with a warning instead of failing.
        """
        if not cam_state:
            return
        state = camera_utils.camera_state_from_session(cam_state)
        if state is None:
            print("Session camera settings are invalid; keeping the current view.")
            return
        camera_utils.apply_camera_state(self.plotter.renderer.GetActiveCamera(), state)
        if state['parallel_scale'] is None:
            self._fit_camera_to_atoms()
        self._ensure_camera_clears_scene()
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def load_session(self):
        _qd = QFileDialog(self.main_window, "Load Session")
        _qd.setOption(QFileDialog.DontUseNativeDialog)
        _qd.setDirectory(_default_dir())
        _qd.setFileMode(QFileDialog.ExistingFile)
        _qd.setNameFilter("Session Files (*.json)")
        fname = _qd.selectedFiles()[0] if _qd.exec_() else ""
        _remember_dir(fname)
        if not fname:
            return
        try:
            with open(fname) as f:
                state = json.load(f)
        except Exception as e:
            QMessageBox.critical(self.main_window, "Load Error", str(e))
            return
        self._read_session(fname, state)

    def _read_session(self, fname, state):
        """Restore a parsed session (version 2 with assets, or a v1.0.0 file list)."""
        if isinstance(state.get('cubes'), list):
            problems = self._restore_session_entries(fname, state['cubes'])
            if problems:
                self._warn("Missing Cubes", "Some cubes could not be restored:\n" + "\n".join(problems))
            if not self.cubes:
                self._warn("No Cubes", "No cubes could be restored from this session.", critical=True)
                return
            self._finish_session_load(fname, state)
            return

        # Older sessions: cube file paths only
        saved_files = state.get('cube_files', [])
        valid = [f for f in saved_files if os.path.isfile(f)]
        missing = [f for f in saved_files if not os.path.isfile(f)]
        if missing:
            self._warn("Missing Files", "Some cube files could not be found:\n" +
                       "\n".join(os.path.basename(m) for m in missing))
        if not valid:
            self._warn("No Files", "No valid cube files found for this session.", critical=True)
            return

        self._restore_session_cubes(valid)
        self._finish_session_load(fname, state)

    def _finish_session_load(self, fname, state):
        self._apply_session_settings(state)
        self._restore_cube_settings(state.get('cube_settings'))
        idx = max(0, min(int(state.get('current_index', 0) or 0), len(self.cubes) - 1))
        self.set_background(self.background_color)
        self.switch_cube(idx)
        if self.cube_list is not None:
            self.cube_list.setCurrentRow(idx)
        self._apply_session_camera(state.get('camera', {}))
        if self.main_window is not None:
            QMessageBox.information(self.main_window, "Session Loaded",
                                    f"Session restored from:\n{fname}")

    def _warn(self, title, text, critical=False):
        """Message box in the app; printed when there is no window (tests, scripts)."""
        if self.main_window is None:
            print(f"{title}: {text}")
        elif critical:
            QMessageBox.critical(self.main_window, title, text)
        else:
            QMessageBox.warning(self.main_window, title, text)
