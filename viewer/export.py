"""
Figures, image sequences, animations and 3D models.

ExportMixin is one part of MultiCubeVisualizer (ChemInsight3D.py),
which inherits it; its methods use the viewer's state through self.
"""
import numpy as np
import pyvista as pv
import os
from path_utils import default_dir as _default_dir, remember_dir as _remember_dir
from contextlib import contextmanager
from rendering import camera as camera_utils
from exports import offscreen as offscreen_export
from exports import animation as animation_export
from exports import model as model_export
from PyQt5.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QComboBox, QCheckBox, QPushButton, QLabel, QLineEdit,
    QFileDialog, QMessageBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QGridLayout
)
from PyQt5.QtCore import Qt
import matplotlib.pyplot as plt
from PIL import Image


class ExportMixin:
    """
    Everything the Export panel writes.
    """

    # ── Figure ────────────────────────────────────────────────────────────────

    @contextmanager
    def _export_overlays_hidden(self):
        """
        Hide the title, orientation axes and every visible 2D overlay for an
        image capture, then restore them, even if the capture fails. Overlays
        that were already hidden stay hidden.
        """
        renderer = self.plotter.renderer
        if self.title_actor:
            renderer.RemoveActor(self.title_actor)
        self.plotter.hide_axes()
        hidden = []
        actors_2d = renderer.GetActors2D()
        actors_2d.InitTraversal()
        actor = actors_2d.GetNextActor2D()
        while actor:
            if actor.GetVisibility():
                actor.VisibilityOff()
                hidden.append(actor)
            actor = actors_2d.GetNextActor2D()
        try:
            yield
        finally:
            for actor in hidden:
                actor.VisibilityOn()
            self._update_title()
            self.plotter.show_axes()
            renderer.GetRenderWindow().Render()

    def save_image(self):
        fmt    = self.format_combo.currentText()
        scale  = int(self.resolution_combo.currentText().rstrip('x'))
        transp = (fmt == 'PNG' and
                  self.transp_bg_check is not None and
                  self.transp_bg_check.isChecked())
        default = os.path.splitext(
            os.path.basename(self.cube_files[self.current_cube_index]))[0]
        _qd = QFileDialog(self.main_window, "Save Figure")
        _qd.setOption(QFileDialog.DontUseNativeDialog)
        _qd.setDirectory(_default_dir())
        _qd.setAcceptMode(QFileDialog.AcceptSave)
        _qd.setFileMode(QFileDialog.AnyFile)
        _qd.selectFile(f"{default}.{fmt.lower()}")
        _qd.setNameFilter(f"{fmt} Files (*.{fmt.lower()})")
        fname = _qd.selectedFiles()[0] if _qd.exec_() else ""
        _remember_dir(fname)
        if not fname: return
        if not fname.lower().endswith(f".{fmt.lower()}"):
            fname += f".{fmt.lower()}"

        try:
            img = Image.fromarray(self._render_export_image(scale, transp))
            if fmt == "PNG":
                img.save(fname, format="PNG", dpi=(300, 300))
            elif fmt in ("PDF", "SVG"):
                fig, ax = plt.subplots(
                    figsize=(img.width / 300, img.height / 300), dpi=300)
                ax.imshow(img); ax.axis("off")
                fig.savefig(fname, format=fmt.lower(),
                            bbox_inches="tight", pad_inches=0, dpi=300)
                plt.close(fig)
        except Exception as e:
            QMessageBox.critical(self.main_window, "Save Error",
                                 f"Could not save the image:\n{e}")
            return

        size_mp = (img.width * img.height) / 1e6
        desc = " (transparent bg)" if transp else ""
        QMessageBox.information(
            self.main_window, "Saved",
            f"Saved: {fname}{desc}\n"
            f"Resolution: {img.width} x {img.height} px  ({size_mp:.1f} MP)"
        )

    # ── Image sequence, animation, 3D model ───────────────────────────────────

    def _build_export_sequence_dialog(self):
        """
        The export-sequence options dialog.

        Returns (dialog, read_options, button_box) where read_options() pulls
        the current widget values as a dict.
        """
        dlg = QDialog(self.main_window)
        dlg.setWindowTitle("Export Image Sequence")
        dlg.setMinimumWidth(380)
        lay = QVBoxLayout(dlg)

        lay.addWidget(QLabel("Output folder:"))
        folder_row = QHBoxLayout()
        folder_edit = QLineEdit(_default_dir())
        folder_btn = QPushButton("Browse…")

        def browse_folder():
            d = self._prompt_directory(dlg)
            if d:
                folder_edit.setText(d)

        folder_btn.clicked.connect(browse_folder)
        folder_row.addWidget(folder_edit)
        folder_row.addWidget(folder_btn)
        lay.addLayout(folder_row)

        prefix_row = QHBoxLayout()
        prefix_row.addWidget(QLabel("Filename prefix:"))
        prefix_edit = QLineEdit("frame")
        prefix_row.addWidget(prefix_edit)
        lay.addLayout(prefix_row)

        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("Resolution:"))
        scale_combo = QComboBox()
        scale_combo.addItems(["1x", "2x", "3x"])
        scale_combo.setCurrentIndex(1)
        scale_row.addWidget(scale_combo)
        lay.addLayout(scale_row)

        transp_seq_check = QCheckBox("Transparent background")
        transp_seq_check.setChecked(False)
        transp_seq_check.setToolTip(
            "Export PNGs with alpha channel — no background colour")
        lay.addWidget(transp_seq_check)

        lay.addWidget(QLabel(
            f"Will export {len(self.cubes)} PNG(s) at current\n"
            "viewpoint, isovalue and rendering settings."))

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("Export")
        lay.addWidget(btns)

        def read_options():
            return {
                "folder": folder_edit.text(),
                "prefix": prefix_edit.text() or "frame",
                "scale": int(scale_combo.currentText().rstrip('x')),
                "transparent": transp_seq_check.isChecked(),
            }

        return dlg, read_options, btns

    def _establish_export_camera(self, cam):
        """
        Fix one viewpoint for the whole sequence and return its camera state.

        The viewpoint comes from the first frame's atom-fit, so every frame
        shares one scale instead of re-fitting (and potentially drifting)
        independently.  Because orbitals overflow that atom-fit frame by
        different amounts, every cube is checked at the fixed orientation and
        the camera backs off to whichever needs the most zoom-out, so no frame
        in the sequence gets clipped.
        """
        self.switch_cube(0)
        self._fit_camera_to_atoms()
        worst_zoom = 1.0
        for i in range(len(self.cubes)):
            self.switch_cube(i)
            worst_zoom = min(worst_zoom, self._scene_overflow_zoom())
        self.switch_cube(0)
        if worst_zoom != 1.0:
            cam.Zoom(worst_zoom)
            self.plotter.renderer.ResetCameraClippingRange()
        return camera_utils.capture_camera_state(cam)

    def _capture_frame(self, scale, transparent):
        """
        Screenshot the current cube at the current camera with the UI overlays
        hidden, then put them back.  Returns the raw RGB(A) array.

        Rendered at the final size in a separate off-screen plotter when
        possible (no tile seams; labels and lines keep their 1x
        proportions), otherwise by tiled magnification of the live window.
        """
        image = offscreen_export.render_full_size(
            self.plotter, self.render_style, scale, transparent)
        if image is not None:
            return image
        with self._export_overlays_hidden():
            self.plotter.renderer.GetRenderWindow().Render()
            # Use `scale=` (vtkWindowToImageFilter magnification) rather than
            # `window_size=`, which actually resizes the embedded Qt render
            # widget — since it's constrained by the surrounding layout, that
            # resize can get clamped, leaving the molecule off-center in the
            # captured buffer instead of centered at the higher resolution.
            return self.plotter.screenshot(return_img=True, scale=scale,
                                           transparent_background=transparent)

    def _render_export_image(self, scale, transparent):
        """
        Capture the current cube for a saved image. Saved images always use
        the molecule's true scale, whatever zoom the user has set for
        inspection: fit to the atoms, zoom out only as far as the isosurface
        needs, capture, then restore the live view (also on failure).
        """
        with self._preserved_camera():
            self._fit_camera_to_atoms(dynamic=True)
            return self._capture_frame(scale, transparent)

    def _sequence_frames(self, scale, transparent):
        """
        Yield one rendered frame (RGB(A) array) per loaded cube, in list order.

        Every frame shares one camera (orientation and scale) from
        _establish_export_camera. Per frame, only the camera's distance may
        grow (_ensure_camera_clears_scene), so a larger orbital later in the
        sequence is not cut by the near plane; apparent size is unchanged.
        The selected cube and the live camera are restored when the generator
        finishes or is closed, so consume it inside contextlib.closing().
        """
        orig_idx = self.current_cube_index
        cam = self.plotter.renderer.GetActiveCamera()
        with self._preserved_camera():
            try:
                export_camera = self._establish_export_camera(cam)
                for i in range(len(self.cubes)):
                    self.switch_cube(i)
                    camera_utils.apply_camera_state(cam, export_camera)
                    self._ensure_camera_clears_scene()
                    self.plotter.renderer.ResetCameraClippingRange()
                    self.plotter.render()
                    yield self._capture_frame(scale, transparent)
            finally:
                self.switch_cube(orig_idx)

    def _write_image_sequence(self, options):
        """
        Render and write one PNG per loaded cube (see _sequence_frames);
        returns the paths written. A failure reports how many were saved.
        """
        from contextlib import closing
        folder = options["folder"]
        saved = []
        try:
            with closing(self._sequence_frames(options["scale"], options["transparent"])) as frames:
                for i, raw in enumerate(frames):
                    out = os.path.join(folder, f"{options['prefix']}_{i+1:04d}.png")
                    Image.fromarray(raw).save(out, format="PNG", dpi=(300, 300))
                    saved.append(out)
        except Exception as e:
            raise RuntimeError(
                f"Export stopped after {len(saved)} of {len(self.cubes)} "
                f"image(s): {e}") from e
        return saved

    def _write_animation(self, options):
        """
        Render every cube (as for the PNG sequence) into one MP4 or GIF at
        options['path'], each shown for options['seconds_per_frame'].
        Returns the number of frames.
        """
        from contextlib import closing
        background = (0, 0, 0) if self.background_color == 'black' else (255, 255, 255)
        with closing(self._sequence_frames(options["scale"], False)) as frames:
            return animation_export.write_animation(
                frames, options["path"], options["format"],
                seconds_per_frame=options["seconds_per_frame"], background=background)

    def _build_export_animation_dialog(self):
        """
        Options for exporting the cube list as an animation. Returns
        (dialog, read_options, button_box) like _build_export_sequence_dialog.
        """
        dlg = QDialog(self.main_window)
        dlg.setWindowTitle("Export Animation")
        dlg.setMinimumWidth(420)
        lay = QVBoxLayout(dlg)

        form = QGridLayout()
        form.addWidget(QLabel("Format:"), 0, 0)
        fmt_combo = QComboBox()
        fmt_combo.addItem("MP4 video", "mp4")
        fmt_combo.addItem("Animated GIF", "gif")
        if not animation_export.mp4_available():
            fmt_combo.model().item(0).setEnabled(False)
            fmt_combo.setItemData(0, "Needs the imageio-ffmpeg package", Qt.ToolTipRole)
            fmt_combo.setCurrentIndex(1)
        form.addWidget(fmt_combo, 0, 1, 1, 2)

        form.addWidget(QLabel("File:"), 1, 0)
        path_edit = QLineEdit(os.path.join(_default_dir(), "orbitals." + fmt_combo.currentData()))
        browse = QPushButton("Browse…")
        form.addWidget(path_edit, 1, 1)
        form.addWidget(browse, 1, 2)

        form.addWidget(QLabel("Resolution:"), 2, 0)
        scale_combo = QComboBox()
        scale_combo.addItems(["1x", "2x"])
        form.addWidget(scale_combo, 2, 1, 1, 2)

        form.addWidget(QLabel("Seconds per cube:"), 3, 0)
        spf_spin = QDoubleSpinBox()
        spf_spin.setRange(0.1, 10.0)
        spf_spin.setSingleStep(0.1)
        spf_spin.setDecimals(1)
        spf_spin.setValue(float(np.clip(self.anim_spf, 0.1, 10.0)))
        form.addWidget(spf_spin, 3, 1, 1, 2)
        lay.addLayout(form)

        def on_format(_i):
            stem, _ext = os.path.splitext(path_edit.text())
            path_edit.setText(f"{stem}.{fmt_combo.currentData()}")
        fmt_combo.currentIndexChanged.connect(on_format)

        def browse_file():
            fmt = fmt_combo.currentData()
            qd = QFileDialog(dlg, "Save Animation")
            qd.setOption(QFileDialog.DontUseNativeDialog)
            qd.setDirectory(os.path.dirname(path_edit.text()) or _default_dir())
            qd.setAcceptMode(QFileDialog.AcceptSave)
            qd.setNameFilter("MP4 video (*.mp4)" if fmt == "mp4" else "Animated GIF (*.gif)")
            qd.selectFile(os.path.basename(path_edit.text()))
            if qd.exec_():
                path = qd.selectedFiles()[0]
                _remember_dir(path)
                if not path.lower().endswith("." + fmt):
                    path += "." + fmt
                path_edit.setText(path)
        browse.clicked.connect(browse_file)

        lay.addWidget(QLabel(
            f"Will render {len(self.cubes)} cube(s) in list order at the current\n"
            "viewpoint, isovalue and rendering settings."))
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("Export")
        lay.addWidget(btns)

        def read_options():
            return {
                "path": path_edit.text(),
                "format": fmt_combo.currentData(),
                "scale": int(scale_combo.currentText().rstrip('x')),
                "seconds_per_frame": spf_spin.value(),
            }

        return dlg, read_options, btns

    def _scene_model_parts(self):
        """
        The shown cube's lobes, atoms and bonds as model_export parts (labels
        and the mesh overlay are left out). Atoms and bonds keep their
        per-point colours.
        """
        parts = []
        for name, mesh, color in (("lobe_positive", self.pos_mesh, self.lobe_pos_color),
                                  ("lobe_negative", self.neg_mesh, self.lobe_neg_color)):
            if mesh is not None and mesh.n_points:
                parts.append({"name": name, "mesh": mesh, "color": pv.Color(color).float_rgb,
                              "opacity": float(self.surface_opacity)})
        for name, actors in (("atoms", self.atom_actors), ("bonds", self.bond_actors)):
            for k, actor in enumerate(actors):
                mesh = pv.wrap(actor.GetMapper().GetInput())
                if mesh is None or mesh.n_points == 0:
                    continue
                color = None if "colors" in mesh.point_data else actor.GetProperty().GetColor()
                parts.append({"name": f"{name}_{k + 1}", "mesh": mesh, "color": color,
                              "opacity": 1.0})
        return parts

    def write_model(self, path, fmt=None):
        """Export the shown scene to path (format from fmt or the extension), in angstrom."""
        cube = self.cubes[self.current_cube_index]
        scale = 0.529177 if cube['unit_bohr'] else 1.0
        return model_export.export_model(self._scene_model_parts(), path, fmt, scale=scale)

    def export_model_file(self):
        if not self.cubes:
            QMessageBox.information(self.main_window, "Export 3D Model",
                                    "Load at least one cube file first.")
            return
        qd = QFileDialog(self.main_window, "Export 3D Model")
        qd.setOption(QFileDialog.DontUseNativeDialog)
        qd.setDirectory(_default_dir())
        qd.setAcceptMode(QFileDialog.AcceptSave)
        filters = [model_export.FORMAT_FILTERS[f] for f in model_export.FORMATS]
        qd.setNameFilters(filters)
        base = os.path.splitext(os.path.basename(self.cube_files[self.current_cube_index]))[0]
        qd.selectFile(base + ".gltf")
        qd.filterSelected.connect(
            lambda flt: qd.selectFile(base + "." + model_export.FORMATS[filters.index(flt)]))
        if not qd.exec_():
            return
        path = qd.selectedFiles()[0]
        _remember_dir(path)
        fmt = model_export.FORMATS[filters.index(qd.selectedNameFilter())]
        if not path.lower().endswith("." + fmt):
            path += "." + fmt
        try:
            self.write_model(path, fmt)
        except Exception as e:
            QMessageBox.critical(self.main_window, "Export Error",
                                 f"The model could not be written:\n{e}")
            return
        QMessageBox.information(self.main_window, "Done",
                                f"Exported the current scene (in Å) to:\n{path}")

    def export_animation(self):
        if len(self.cubes) < 1:
            QMessageBox.information(self.main_window, "Export Animation",
                                    "Load at least one cube file first.")
            return
        dlg, read_options, btns = self._build_export_animation_dialog()
        btns.rejected.connect(dlg.reject)

        def do_export():
            options = read_options()
            folder = os.path.dirname(os.path.abspath(options["path"]))
            if not os.path.isdir(folder):
                QMessageBox.warning(dlg, "Error", "Folder does not exist.")
                return
            dlg.accept()
            try:
                n = self._write_animation(options)
            except Exception as e:
                QMessageBox.critical(self.main_window, "Export Error",
                                     f"The animation could not be written:\n{e}")
                return
            QMessageBox.information(self.main_window, "Done",
                                    f"Exported {n} frame(s) to:\n{options['path']}")

        btns.accepted.connect(do_export)
        dlg.exec_()

    def export_image_sequence(self):
        if len(self.cubes) < 1:
            QMessageBox.information(self.main_window, "Export Sequence",
                                    "Load at least one cube file first.")
            return

        dlg, read_options, btns = self._build_export_sequence_dialog()
        btns.rejected.connect(dlg.reject)

        def do_export():
            options = read_options()
            if not os.path.isdir(options["folder"]):
                QMessageBox.warning(dlg, "Error", "Folder does not exist.")
                return
            dlg.accept()
            try:
                saved = self._write_image_sequence(options)
            except Exception as e:
                QMessageBox.critical(self.main_window, "Export Error", str(e))
                return
            QMessageBox.information(
                self.main_window, "Done",
                f"Exported {len(saved)} image(s) to:\n{options['folder']}")

        btns.accepted.connect(do_export)
        dlg.exec_()

    # ── Export panel ──────────────────────────────────────────────────────────

    def _build_export_content(self, parent):
        lay = QVBoxLayout(parent); lay.setContentsMargins(14,12,14,14); lay.setSpacing(10)
        lay.addWidget(QLabel("<b>Save Current View</b>"))
        fr = QHBoxLayout()
        fr.addWidget(QLabel("Format:"))
        self.format_combo = QComboBox(); self.format_combo.addItems(["PNG","PDF","SVG"])
        fr.addWidget(self.format_combo)
        fr.addWidget(QLabel("Res:"))
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems(["1x","2x","3x","4x"]); self.resolution_combo.setCurrentIndex(1)
        fr.addWidget(self.resolution_combo); lay.addLayout(fr)
        self.transp_bg_check = QCheckBox("Transparent background (PNG only)")
        lay.addWidget(self.transp_bg_check)
        sb = QPushButton("Save Figure…"); self._connect_dropdown_action(sb, self.save_image); lay.addWidget(sb)
        lay.addWidget(self._separator())
        lay.addWidget(QLabel("<b>Image Sequence</b>"))
        seq = QPushButton("Export All Cubes as PNG Sequence…")
        self._connect_dropdown_action(seq, self.export_image_sequence); lay.addWidget(seq)
        anim = QPushButton("Export Animation (MP4 / GIF)…")
        anim.setToolTip("All cubes in list order as one video or animated GIF")
        self._connect_dropdown_action(anim, self.export_animation); lay.addWidget(anim)
        model = QPushButton("Export 3D Model (glTF / OBJ / PLY / STL)…")
        model.setToolTip("The shown lobes, atoms and bonds as a 3D model, in ångström")
        self._connect_dropdown_action(model, self.export_model_file); lay.addWidget(model)
