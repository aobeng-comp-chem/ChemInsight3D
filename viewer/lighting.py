"""
Lighting, materials and the Lighting panel.

LightingMixin is one part of MultiCubeVisualizer (ChemInsight3D.py),
which inherits it; its methods use the viewer's state through self.
"""
import dataclasses
from rendering import style as rendering_style
from rendering.compatibility import configure_render_window, write_render_report
from PyQt5.QtWidgets import (
    QVBoxLayout, QSlider, QCheckBox, QPushButton, QLabel, QButtonGroup,
    QRadioButton, QSpinBox, QDoubleSpinBox, QGridLayout
)
from PyQt5.QtCore import Qt, QTimer, QSignalBlocker


class LightingMixin:
    """
    The render style (lights, materials, depth peeling) and the Lighting panel
    that edits it.
    """

    # ── Render style: lights, materials, depth peeling ────────────────────────

    def _configure_renderer(self):
        """Apply self.render_style to the plotter (the plotter has no lights of its own)."""
        configure_render_window(self.plotter, getattr(self, "safe_render", False))
        rendering_style.apply_render_style(self.plotter, self.render_style)
        rendering_style.install_auto_render_passes(self.plotter, lambda: self.render_style)
        if self._label_observer is None:
            self._label_observer = self.plotter.ren_win.AddObserver(
                "StartEvent", lambda *_: self._update_atom_label_offsets())

    def _write_render_report(self):
        """Capture the live Qt render context after the window has been shown."""
        try:
            self.plotter.render()
            write_render_report(self.plotter, self.render_report_path)
            self.main_window.statusBar().showMessage(
                f"Graphics report saved: {self.render_report_path}", 15000)
        except Exception as exc:
            self.main_window.statusBar().showMessage(
                f"Could not write graphics report: {exc}", 15000)

    def _set_render_style(self, style):
        """
        Make `style` current: lights and peeling on the renderer, the material
        preset on every existing actor, and every lighting widget. Session
        loading and preset changes go through here.
        """
        self.render_style = style
        if style.preset != rendering_style.CUSTOM:
            self._style_base_preset = style.preset
        self._configure_renderer()
        self._restyle_actors()
        self._sync_style_widgets()
        self.plotter.render()

    def _restyle_actors(self):
        """Apply the current material preset to the actors already in the scene."""
        groups = (('lobe', [self.pos_actor, self.neg_actor]),
                  ('atom', self.atom_actors),
                  ('bond', self.bond_actors),
                  ('highlight', self.selected_atom_highlights))
        for actor_class, actors in groups:
            material = self.render_style.material(actor_class)
            for actor in actors:
                if actor is not None:
                    rendering_style.apply_material(actor, material)

    def _sync_style_widgets(self):
        """Show self.render_style in the lighting widgets without triggering their handlers."""
        if not self._light_preset_buttons:
            return
        style, light = self.render_style, self.render_style.lighting
        widgets = list(self._light_preset_buttons.values()) + [self.rim_check, self.lock_check]
        widgets += [w for pair in self._light_widgets.values() for w in pair if w is not None]
        blockers = [QSignalBlocker(w) for w in widgets]
        # Custom checks neither preset: the group must allow that for a moment.
        self._light_preset_group.setExclusive(False)
        for name, button in self._light_preset_buttons.items():
            button.setChecked(name == style.preset)
        self._light_preset_group.setExclusive(True)
        custom = style.preset == rendering_style.CUSTOM
        self._light_custom_label.setText(f"Custom (edited from {self._style_base_preset})")
        self._light_custom_label.setVisible(custom)
        for name, value in (('key_azimuth', light.key_azimuth),
                            ('key_elevation', light.key_elevation),
                            ('key_intensity', light.key_intensity),
                            ('fill_ratio', light.fill_ratio * 100),
                            ('headlight', light.headlight)):
            slider, spin = self._light_widgets[name]
            spin.setValue(value if isinstance(spin, QDoubleSpinBox) else int(round(value)))
            if slider is not None:
                slider.setValue(int(round(value)))
        for name, (text, tip) in self.LIGHT_LABELS[light.layout].items():
            self._light_labels[name].setText(text)
            self._light_labels[name].setToolTip(tip)
        self.rim_check.setEnabled(light.layout == 'kit')
        self.rim_check.setToolTip("" if light.layout == 'kit'
                                  else "Glossy's four-light layout has no rim lights")
        self.rim_check.setChecked(light.rim_lights)
        self.lock_check.setChecked(light.lock_to_camera)
        for blocker in blockers:
            blocker.unblock()

    def _lighting_from_widgets(self):
        """The current LightingSettings with the user-adjustable values read from the widgets."""
        value = lambda name: self._light_widgets[name][1].value()
        light = self.render_style.lighting
        lock = self.lock_check.isChecked()
        if lock:
            frame = None
        elif light.lock_to_camera or light.scene_frame is None:
            # Released just now: freeze the lights where the camera has them,
            # so the image does not jump.
            frame = rendering_style.camera_frame(self.plotter.renderer.GetActiveCamera())
        else:
            frame = light.scene_frame
        return dataclasses.replace(
            light,
            key_azimuth=float(value('key_azimuth')),
            key_elevation=float(value('key_elevation')),
            key_intensity=float(value('key_intensity')),
            fill_ratio=float(value('fill_ratio')) / 100.0,
            headlight=float(value('headlight')),
            rim_lights=self.rim_check.isChecked(),
            lock_to_camera=lock,
            scene_frame=frame)

    def _on_lighting_widget_changed(self, *_):
        """Any manual lighting change makes the style Custom; the redraw is debounced."""
        self.render_style = dataclasses.replace(
            self.render_style, preset=rendering_style.CUSTOM,
            lighting=self._lighting_from_widgets())
        self._sync_style_widgets()
        if self._lighting_timer is None:
            self._lighting_timer = QTimer(self.main_window)
            self._lighting_timer.setSingleShot(True)
            self._lighting_timer.setInterval(30)
            self._lighting_timer.timeout.connect(self._apply_lighting_now)
        self._lighting_timer.start()

    def _apply_lighting_now(self):
        rendering_style.apply_lighting(self.plotter.renderer, self.render_style.lighting)
        self.plotter.render()

    def set_lighting_preset(self, name):
        """Switch to a lighting preset (rendering_style.STYLE_PRESETS); edits are discarded."""
        if name in rendering_style.STYLE_PRESETS and name != self.render_style.preset:
            self._set_render_style(self.render_style.with_preset(name))

    def _reset_lighting(self):
        """Restore the preset the current settings started from."""
        self._set_render_style(self.render_style.with_preset(self._style_base_preset))

    # ── Lighting panel ────────────────────────────────────────────────────────

    LIGHTING_TIPS = {
        rendering_style.DEFAULT_PRESET:
            "The lights and surface materials of ChemInsight3D v1.0.0",
        rendering_style.GLOSSY_PRESET:
            "Bright, even lighting from four directions with strong white highlights",
    }

    # Lighting control labels per rig layout: name -> (label, tooltip).
    LIGHT_LABELS = {
        'kit': {
            'key_azimuth': ("Key azimuth", "0° = from the viewer, positive = from the right"),
            'key_elevation': ("Key elevation", "Positive = from above"),
            'key_intensity': ("Key intensity", ""),
            'fill_ratio': ("Fill", "Fill light as a percentage of the key; it sits opposite the key"),
        },
        'quad': {
            'key_azimuth': ("Azimuth (±)", "The four lights sit this far left and right of the viewer"),
            'key_elevation': ("Elevation (±)", "The four lights sit this far above and below the viewer"),
            'key_intensity': ("Intensity", "Intensity of each upper light"),
            'fill_ratio': ("Lower pair", "The two lower lights as a percentage of the upper pair"),
        },
    }

    def _build_lighting_content(self, parent):
        lay = QVBoxLayout(parent); lay.setContentsMargins(14,12,14,14); lay.setSpacing(8)
        lay.addWidget(QLabel("<b>Lighting</b>"))
        group = QButtonGroup(parent); group.setExclusive(True)
        self._light_preset_buttons = {}
        for name in rendering_style.STYLE_PRESETS:
            button = QRadioButton(name)
            button.setToolTip(self.LIGHTING_TIPS.get(name, ""))
            button.toggled.connect(lambda on, n=name: on and self.set_lighting_preset(n))
            group.addButton(button); lay.addWidget(button)
            self._light_preset_buttons[name] = button
        self._light_preset_group = group
        self._light_custom_label = QLabel("")
        self._light_custom_label.setToolTip("A control below was changed; Reset to Preset undoes it")
        lay.addWidget(self._light_custom_label)

        grid = QGridLayout(); grid.setHorizontalSpacing(6)
        self._light_widgets = {}
        self._light_labels = {}

        def add_row(row, name, label, lo, hi, step, decimals, suffix, slider=True, tip=""):
            lbl = QLabel(label); lbl.setToolTip(tip)
            self._light_labels[name] = lbl
            spin = QDoubleSpinBox() if decimals else QSpinBox()
            if decimals:
                spin.setDecimals(decimals)
            spin.setRange(lo, hi); spin.setSingleStep(step); spin.setSuffix(suffix)
            spin.setToolTip(tip)
            sld = None
            if slider:
                sld = QSlider(Qt.Horizontal); sld.setRange(int(lo), int(hi)); sld.setToolTip(tip)
                sld.valueChanged.connect(spin.setValue)
                spin.valueChanged.connect(
                    lambda v, s=sld: (s.blockSignals(True), s.setValue(int(round(v))),
                                      s.blockSignals(False)))
                grid.addWidget(sld, row, 1)
            spin.valueChanged.connect(self._on_lighting_widget_changed)
            grid.addWidget(lbl, row, 0)
            grid.addWidget(spin, row, 2 if slider else 1, 1, 1 if slider else 2)
            self._light_widgets[name] = (sld, spin)

        add_row(0, 'key_azimuth', "Key azimuth", -180, 180, 5, 0, "°",
                tip="0° = from the viewer, positive = from the right")
        add_row(1, 'key_elevation', "Key elevation", -90, 90, 5, 0, "°",
                tip="Positive = from above")
        add_row(2, 'key_intensity', "Key intensity", 0.0, 1.5, 0.05, 2, "", slider=False)
        add_row(3, 'fill_ratio', "Fill", 0, 100, 5, 0, " %",
                tip="Fill light as a percentage of the key; it sits opposite the key")
        add_row(4, 'headlight', "Headlight", 0.0, 0.5, 0.05, 2, "", slider=False,
                tip="Light from the viewer's position")
        lay.addLayout(grid)

        self.rim_check = QCheckBox("Back / rim lights")
        self.rim_check.toggled.connect(self._on_lighting_widget_changed)
        lay.addWidget(self.rim_check)
        self.lock_check = QCheckBox("Lock lights to camera")
        self.lock_check.setToolTip(
            "Off: lights stay fixed in the scene, so shading changes as the molecule turns")
        self.lock_check.toggled.connect(self._on_lighting_widget_changed)
        lay.addWidget(self.lock_check)
        reset_btn = QPushButton("Reset to Preset")
        reset_btn.clicked.connect(self._reset_lighting)
        lay.addWidget(reset_btn)
        self._sync_style_widgets()
