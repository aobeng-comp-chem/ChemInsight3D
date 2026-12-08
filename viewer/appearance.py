"""
The Appearance panel and the state it edits.

AppearanceMixin is one part of MultiCubeVisualizer (ChemInsight3D.py),
which inherits it; its methods use the viewer's state through self.
"""
from rendering import appearance as appearance
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QSlider, QCheckBox, QPushButton,
    QLabel, QButtonGroup, QFrame, QGridLayout, QScrollArea, QToolButton,
    QColorDialog
)
from PyQt5.QtCore import Qt, QTimer, QSignalBlocker
from PyQt5.QtGui import QColor, QPixmap, QPainter, QIcon
from .common import APPEARANCE_DEBOUNCE_MS
from rendering import mesh as mesh_rendering


class AppearanceMixin:
    """
    Molecule representation and sizes, lobe colours and opacity, background,
    mesh and labels.
    """

    # ── Appearance: state, widgets and handlers ───────────────────────────────
    #
    # The viewer's attributes are the single source of truth for appearance;
    # appearance.AppearanceSettings is only a snapshot of them, for sessions
    # and resets. Every change goes: update the attribute -> touch only the
    # actors it affects -> sync the widgets under signal blockers -> render
    # once. Syncing widgets never changes the scene.

    def _appearance_settings(self):
        """Snapshot of the current appearance."""
        return appearance.AppearanceSettings(
            representation=self.current_mol_theme,
            atom_scale=self.atom_scale, bond_scale=self.bond_scale,
            palette=self.lobe_palette,
            positive_rgb=tuple(self.lobe_pos_color), negative_rgb=tuple(self.lobe_neg_color),
            surface_opacity=self.surface_opacity, background=self.background_color,
            close_open_lobes=self.close_open_lobes, show_mesh=self.show_wireframe,
            show_atom_labels=self.show_atom_labels, mesh_line_width=self.mesh_line_width)

    def _apply_appearance_settings(self, settings, rebuild=True):
        """
        Make `settings` the current appearance and show it in the panel.
        rebuild=False only sets state and widgets (session loading rebuilds
        the scene itself right after). Lighting and camera are not touched.
        """
        self._cancel_pending_appearance_updates()
        s = settings
        self.current_mol_theme = s.representation
        self.atom_scale, self.bond_scale = s.atom_scale, s.bond_scale
        self.lobe_palette = s.palette
        self.lobe_pos_color, self.lobe_neg_color = tuple(s.positive_rgb), tuple(s.negative_rgb)
        self._base_lobe_pos_color = self.lobe_pos_color
        self._base_lobe_neg_color = self.lobe_neg_color
        self.surface_opacity = s.surface_opacity
        self.close_open_lobes = s.close_open_lobes
        self.show_wireframe = s.show_mesh
        self.mesh_line_width = s.mesh_line_width
        self.show_atom_labels = s.show_atom_labels
        self.background_color = s.background
        if rebuild and self.plotter is not None:
            self.plotter.set_background(self.background_color)
            if self.cubes:
                self.update_visualization()
            else:
                self.plotter.render()
        self._sync_appearance_widgets()

    def reset_appearance_defaults(self):
        """Appearance back to defaults; camera, lighting, isovalue and data are kept."""
        for cube in self.cubes:
            cube.pop('contour_colors', None)
        self._apply_appearance_settings(appearance.AppearanceSettings())

    def _appearance_widget_list(self):
        w = self._appearance_widgets
        flat = []
        for value in w.values():
            flat.extend(value.values() if isinstance(value, dict) else [value])
        return [x for x in flat if x is not None]

    def _sync_appearance_widgets(self):
        """Show the current appearance in every Appearance widget."""
        w = self._appearance_widgets
        if not w:
            return
        blockers = [QSignalBlocker(x) for x in self._appearance_widget_list()]
        for name, button in w['representation'].items():
            button.setChecked(name == self.current_mol_theme)
        mode = self.MOLECULE_THEMES[self.current_mol_theme]['mode']
        w['atom_slider'].setValue(int(round(self.atom_scale * 100)))
        w['atom_value'].setText(f"{self.atom_scale:.2f}×")
        w['bond_slider'].setValue(int(round(self.bond_scale * 100)))
        w['bond_value'].setText(f"{self.bond_scale:.2f}×")
        atoms_shown = mode not in ('sticks', 'tubes')
        bonds_shown = self.MOLECULE_THEMES[self.current_mol_theme]['bond_radius_A'] > 0
        no_atoms = f"{self.current_mol_theme} draws no atom spheres; Bond thickness sizes the ends"
        for key, shown, why in (('atom', atoms_shown, no_atoms),
                                ('bond', bonds_shown, "Space Filling draws no bonds")):
            for part in (w[f'{key}_slider'], w[f'{key}_value'], w[f'{key}_label']):
                part.setEnabled(shown)
                part.setToolTip("" if shown else why)
        combo = w['palette']
        index = combo.findData(self.lobe_palette)
        combo.setCurrentIndex(index if index >= 0 else combo.findData(appearance.CUSTOM_PALETTE))
        for key, color in (('positive_swatch', self.lobe_pos_color),
                           ('negative_swatch', self.lobe_neg_color)):
            w[key].setStyleSheet(self._swatch_style(color))
        w['opacity_slider'].setValue(int(round(self.surface_opacity * 100)))
        w['opacity_value'].setText(f"{self.surface_opacity * 100:.0f} %")
        w['mesh'].setChecked(self.show_wireframe)
        w['mesh_width_slider'].setValue(int(round(self.mesh_line_width * 100)))
        w['mesh_width_value'].setText(f"{self.mesh_line_width:.2f} px")
        for part in (w['mesh_width_label'], w['mesh_width_slider'], w['mesh_width_value']):
            part.setEnabled(self.show_wireframe)
        w['close_lobes'].setChecked(self.close_open_lobes)
        for color, button in w['background'].items():
            button.setChecked(color == self.background_color)
        w['labels'].setChecked(self.show_atom_labels)
        w['population'].setChecked(self.show_population_info)
        for blocker in blockers:
            blocker.unblock()

    @staticmethod
    def _swatch_style(rgb):
        r, g, b = (int(round(c * 255)) for c in rgb)
        return (f"QPushButton {{ background:rgb({r},{g},{b}); border:2px solid #cdd6f4;"
                f" border-radius:4px; min-width:44px; min-height:20px; }}"
                f"QPushButton:focus {{ border:2px solid #89b4fa; }}")

    # ── Molecule ──────────────────────────────────────────────────────────────

    def set_molecule_theme(self, theme_name):
        """
        Switch the molecular representation. Only atom, bond and label
        actors change; the orbital surfaces, isovalue and camera are untouched
        (this used to rebuild and re-contour the whole scene).
        """
        self.current_mol_theme = theme_name
        self._cancel_pending_appearance_updates()
        self._rebuild_molecule()
        self._sync_appearance_widgets()
        self._update_title()
        self.plotter.render()

    def _rebuild_molecule(self, atoms=True, bonds=True):
        """Rebuild the atom and/or bond meshes and re-place the labels."""
        if not self.cubes:
            return
        if bonds:
            for a in self.bond_actors:
                self.plotter.remove_actor(a)
            self.bond_actors = []
            self._add_bonds()
        if atoms:
            for a in self.atom_actors:
                self.plotter.remove_actor(a)
            self.atom_actors = []
            self._add_atoms()
            self._update_selected_highlights()
        self._update_atom_label_offsets(force=True)

    def update_atom_scale(self, slider_value):
        """Set the atom size (percent) and rebuild the atom mesh now."""
        self.atom_scale = slider_value / 100.0
        self._cancel_pending_appearance_updates()
        self._rebuild_molecule(bonds=False)
        self._sync_appearance_widgets()
        self.plotter.render()

    def update_bond_scale(self, slider_value):
        """Set the bond thickness (percent) and rebuild the bond mesh now."""
        self.bond_scale = slider_value / 100.0
        self._cancel_pending_appearance_updates()
        self._rebuild_molecule(atoms=False)
        self._sync_appearance_widgets()
        self.plotter.render()

    def _on_size_slider(self, which, slider_value):
        """
        Slider drag: the value and its readout update at once; the mesh
        rebuild is coalesced (APPEARANCE_DEBOUNCE_MS) and always uses the
        latest value, so the final mesh matches where the slider stopped.
        """
        if which == 'atoms':
            self.atom_scale = slider_value / 100.0
            self._appearance_widgets['atom_value'].setText(f"{self.atom_scale:.2f}×")
        else:
            self.bond_scale = slider_value / 100.0
            self._appearance_widgets['bond_value'].setText(f"{self.bond_scale:.2f}×")
        self._pending_appearance_parts.add(which)
        if self._appearance_timer is None:
            self._appearance_timer = QTimer(self.main_window)
            self._appearance_timer.setSingleShot(True)
            self._appearance_timer.setInterval(APPEARANCE_DEBOUNCE_MS)
            self._appearance_timer.timeout.connect(self._flush_appearance_updates)
        self._appearance_timer.start()

    def _flush_appearance_updates(self):
        parts, self._pending_appearance_parts = self._pending_appearance_parts, set()
        if parts and self.cubes:
            self._rebuild_molecule(atoms='atoms' in parts, bonds='bonds' in parts)
            self.plotter.render()

    def _cancel_pending_appearance_updates(self):
        """Drop queued slider rebuilds (new data, a session load or a direct change)."""
        if self._appearance_timer is not None:
            self._appearance_timer.stop()
        self._pending_appearance_parts = set()

    # ── Orbital surface ───────────────────────────────────────────────────────

    def update_opacity(self, slider_value):
        opacity = slider_value / 100.0
        self.surface_opacity = opacity
        if self._appearance_widgets:
            self._appearance_widgets['opacity_value'].setText(f"{opacity * 100:.0f} %")
        for actor in (self.pos_actor, self.neg_actor):
            if actor:
                actor.GetProperty().SetOpacity(opacity)
        self._update_title()
        self._update_population_overlay()
        self.plotter.render()

    def set_lobe_palette(self, palette_id):
        """Apply a named phase palette. 'Custom' is reached by editing a colour."""
        palette = appearance.PALETTES_BY_ID.get(palette_id)
        if palette is None:
            self._sync_appearance_widgets()
            return
        self._set_lobe_colors(palette.positive, palette.negative, palette.id)

    def _set_lobe_colors(self, positive, negative, palette_id=None):
        """
        Recolour the lobes in place (no re-contouring, no new actors). The
        palette becomes the matching named one, or Custom. The current cube
        keeps these colours, and cubes without their own colours follow them.
        """
        self.lobe_pos_color, self.lobe_neg_color = tuple(positive), tuple(negative)
        self._base_lobe_pos_color, self._base_lobe_neg_color = self.lobe_pos_color, self.lobe_neg_color
        self.lobe_palette = palette_id or appearance.palette_for_colors(positive, negative)
        if self.cubes and 0 <= self.current_cube_index < len(self.cubes):
            self.cubes[self.current_cube_index]['contour_colors'] = {
                'positive_rgb': self.lobe_pos_color,
                'negative_rgb': self.lobe_neg_color,
            }
        for actor, color in ((self.pos_actor, self.lobe_pos_color),
                             (self.neg_actor, self.lobe_neg_color)):
            if actor is None:
                continue
            actor.GetProperty().SetColor(*color)
            back = actor.GetBackfaceProperty()
            if back is not None:
                back.SetColor(*(0.6 * c for c in color))
        self._sync_appearance_widgets()
        self.plotter.render()

    def _pick_lobe_color(self, sign):
        """Colour dialog for one phase (sign '+' or '-'); no alpha, opacity has its own slider."""
        current = self.lobe_pos_color if sign == '+' else self.lobe_neg_color
        title = "Positive-phase (+) lobe colour" if sign == '+' else "Negative-phase (−) lobe colour"
        chosen = QColorDialog.getColor(QColor.fromRgbF(*current), self.main_window, title)
        if not chosen.isValid():
            return
        rgb = (chosen.redF(), chosen.greenF(), chosen.blueF())
        if sign == '+':
            self._set_lobe_colors(rgb, self.lobe_neg_color)
        else:
            self._set_lobe_colors(self.lobe_pos_color, rgb)

    def swap_lobe_colors(self):
        """Swap the two display colours only; orbital phases and data are unchanged."""
        self._set_lobe_colors(self.lobe_neg_color, self.lobe_pos_color)

    # ── Scene and annotations ─────────────────────────────────────────────────

    def set_background(self, color: str):
        """
        Set the 3D background (a scene setting saved in sessions; separate
        from the Qt light/dark theme). Text and label colours follow it;
        the lighting does not change.
        """
        self.background_color = color
        self.plotter.set_background(color)
        self._update_title()
        self._update_population_overlay()
        fg = self._label_color()
        for actor in self.atom_label_actors:
            actor.GetTextProperty().SetColor(*fg)
        self._sync_appearance_widgets()
        self.plotter.render()

    def _label_color(self):
        return (0.05, 0.05, 0.05) if self.background_color == 'white' else (1.0, 1.0, 1.0)

    def toggle_wireframe(self, state):
        """Mesh overlay on or off; the lobes are not re-contoured."""
        self.show_wireframe = bool(state)
        self._rebuild_mesh_overlay()
        self._sync_appearance_widgets()
        self._update_title(); self.plotter.render()

    def update_mesh_line_width(self, slider_value):
        """Thicker or thinner mesh lines; the overlay is not rebuilt."""
        lo, hi = appearance.MESH_LINE_WIDTH_RANGE
        self.mesh_line_width = min(max(slider_value / 100.0, lo), hi)
        if self._appearance_widgets:
            self._appearance_widgets['mesh_width_value'].setText(f"{self.mesh_line_width:.2f} px")
        for actor in (self.pos_wire_actor, self.neg_wire_actor):
            if actor is not None:
                if getattr(self, "safe_render", False):
                    actor.GetProperty().SetLineWidth(self.mesh_line_width)
                else:
                    mesh_rendering.set_grid_width(actor, self.mesh_line_width)
        self.plotter.render()

    def toggle_atom_labels(self, state):
        self.show_atom_labels = bool(state)
        for a in self.atom_label_actors:
            self.plotter.renderer.RemoveActor(a)
        self.atom_label_actors = []
        self._label_atom_indices = []
        if self.show_atom_labels and self.cubes:
            self._add_atom_labels()
        self._sync_appearance_widgets()
        self.plotter.render()

    # ── Appearance panel ──────────────────────────────────────────────────────

    def _build_appearance_content(self, parent):
        """
        Appearance panel: Molecule / Orbital Surface / Scene & Annotations,
        in a scroll area so it fits short windows. Every widget is kept in
        self._appearance_widgets so _sync_appearance_widgets can show the
        current state after loads, resets and programmatic changes.
        """
        outer = QVBoxLayout(parent); outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # The body needs the dropdown's own background: inside a scroll area it
        # otherwise gets Qt's default light palette under the panel's light text.
        scroll.setStyleSheet("QScrollArea { background:transparent; border:none; }"
                             "QWidget#appearanceBody { background:#2a2a3e; }")
        body = QWidget(); body.setObjectName("appearanceBody")
        scroll.setWidget(body)
        outer.addWidget(scroll)
        parent._scroll_body = body           # _position_dropdown sizes the panel from this

        lay = QVBoxLayout(body); lay.setContentsMargins(14, 12, 14, 14); lay.setSpacing(8)
        w = {}
        SEGMENT = ("QPushButton { padding:4px 6px; }"
                   "QPushButton:checked { background:#89b4fa; color:#1e1e2e; font-weight:bold; }")

        def section(title):
            label = QLabel(f"<b>{title}</b>")
            label.setStyleSheet("color:#89b4fa; font-size:10pt; padding-top:4px;")
            lay.addWidget(label)

        def segmented(options, handler, tip="", columns=None):
            """Exclusive buttons in one row, or in rows of `columns`."""
            row = QGridLayout(); row.setSpacing(4)
            columns = columns or len(options)
            group = QButtonGroup(body); group.setExclusive(True)
            buttons = {}
            for i, (value, text) in enumerate(options):
                b = QPushButton(text); b.setCheckable(True); b.setStyleSheet(SEGMENT)
                b.setToolTip(tip)
                b.clicked.connect(lambda _, v=value: handler(v))
                group.addButton(b); row.addWidget(b, i // columns, i % columns)
                buttons[value] = b
            lay.addLayout(row)
            return buttons, group

        def slider_row(grid, row, label, lo, hi, handler, tip):
            name = QLabel(label); name.setToolTip(tip)
            slider = QSlider(Qt.Horizontal); slider.setRange(lo, hi); slider.setToolTip(tip)
            slider.setAccessibleName(label)
            slider.valueChanged.connect(handler)
            value = QLabel(""); value.setMinimumWidth(44)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(name, row, 0); grid.addWidget(slider, row, 1); grid.addWidget(value, row, 2)
            return name, slider, value

        # ── Molecule ──
        section("Molecule")
        w['representation'], self._representation_group = segmented(
            [("Ball and Stick", "Ball && Stick"), ("Sticks", "Sticks"), ("Tubes", "Tubes"),
             ("Space Filling", "Space Fill")],
            self.set_molecule_theme, "Molecular representation", columns=2)
        grid = QGridLayout(); grid.setHorizontalSpacing(8)
        w['atom_label'], w['atom_slider'], w['atom_value'] = slider_row(
            grid, 0, "Atom size", 25, 300, lambda v: self._on_size_slider('atoms', v),
            "Atom sphere size relative to the default")
        w['bond_label'], w['bond_slider'], w['bond_value'] = slider_row(
            grid, 1, "Bond thickness", 25, 300, lambda v: self._on_size_slider('bonds', v),
            "Bond tube thickness relative to the default")
        lay.addLayout(grid)
        lay.addWidget(self._separator())

        # ── Orbital surface ──
        section("Orbital Surface")
        palette_row = QHBoxLayout()
        palette_row.addWidget(QLabel("Phase colours"))
        combo = QComboBox()
        combo.setToolTip("Colours of the positive (+) and negative (−) orbital phases. "
                         "These are phase signs, not electric charge.")
        for p in appearance.PALETTES:
            combo.addItem(self._palette_icon(p.positive, p.negative), p.label, p.id)
        combo.addItem(appearance.CUSTOM_LABEL, appearance.CUSTOM_PALETTE)
        combo.activated.connect(lambda i: self.set_lobe_palette(combo.itemData(i)))
        palette_row.addWidget(combo, 1)
        lay.addLayout(palette_row)
        w['palette'] = combo

        swatch_row = QHBoxLayout(); swatch_row.setSpacing(6)
        for key, sign, text, name in (('positive_swatch', '+', "+", "Positive (+)"),
                                      ('negative_swatch', '-', "−", "Negative (−)")):
            sign_label = QLabel(f"<b>{text}</b>"); sign_label.setToolTip(f"{name} phase")
            swatch_row.addWidget(sign_label)
            b = QPushButton("")
            b.setToolTip(f"Choose the {name.lower()} phase colour")
            b.setAccessibleName(f"{name} phase colour")
            b.clicked.connect(lambda _, s=sign: self._pick_lobe_color(s))
            swatch_row.addWidget(b)
            w[key] = b
        swap = QPushButton("⇄ Swap")
        swap.setToolTip("Swap the two phase colours (display only; the orbital is unchanged)")
        swap.setAccessibleName("Swap phase colours")
        swap.clicked.connect(self.swap_lobe_colors)
        swatch_row.addWidget(swap); swatch_row.addStretch()
        lay.addLayout(swatch_row)

        grid = QGridLayout(); grid.setHorizontalSpacing(8)
        _, w['opacity_slider'], w['opacity_value'] = slider_row(
            grid, 0, "Surface opacity", 10, 100, self.update_opacity,
            "Opacity of both orbital lobes")
        lay.addLayout(grid)
        self.opacity_slider = w['opacity_slider']

        w['mesh'] = QCheckBox("Mesh overlay on lobes")
        w['mesh'].setToolTip("Grid lines on the lobes that show their shape")
        w['mesh'].toggled.connect(self.toggle_wireframe)
        lay.addWidget(w['mesh'])
        grid = QGridLayout(); grid.setHorizontalSpacing(8)
        w['mesh_width_label'], w['mesh_width_slider'], w['mesh_width_value'] = slider_row(
            grid, 0, "Mesh line width", int(appearance.MESH_LINE_WIDTH_RANGE[0] * 100),
            int(appearance.MESH_LINE_WIDTH_RANGE[1] * 100), self.update_mesh_line_width,
            "Thickness of the mesh lines on the lobes, in pixels")
        lay.addLayout(grid)

        advanced_btn = QToolButton()
        advanced_btn.setText("Advanced surface options")
        advanced_btn.setCheckable(True)
        advanced_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        advanced_btn.setArrowType(Qt.RightArrow)
        advanced_btn.setStyleSheet("QToolButton { color:#cdd6f4; border:none; }")
        advanced = QWidget()
        adv_lay = QVBoxLayout(advanced); adv_lay.setContentsMargins(18, 0, 0, 0)
        w['close_lobes'] = QCheckBox("Close lobes at cube boundary")
        w['close_lobes'].setToolTip(
            "Pads the grid with one layer of zeros before contouring, so a lobe "
            "cut by the edge of the cube grid gets a flat face where the box "
            "truncated it instead of an opening. The orbital values are unchanged.")
        w['close_lobes'].toggled.connect(self.toggle_close_open_lobes)
        adv_lay.addWidget(w['close_lobes'])
        advanced.setVisible(False)

        def toggle_advanced(checked):
            advanced.setVisible(checked)
            advanced_btn.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
            self._fit_dropdown_height(parent)

        advanced_btn.toggled.connect(toggle_advanced)
        lay.addWidget(advanced_btn)
        lay.addWidget(advanced)
        lay.addWidget(self._separator())

        # ── Scene & annotations ──
        section("Scene &amp; Annotations")
        bg_row = QHBoxLayout(); bg_row.addWidget(QLabel("Background"))
        lay.addLayout(bg_row)
        w['background'], self._background_group = segmented(
            [("black", "Black"), ("white", "White")], self.set_background,
            "3D scene background (saved with sessions; separate from the interface theme)")
        w['labels'] = QCheckBox("Show atom labels")
        w['labels'].toggled.connect(self.toggle_atom_labels)
        lay.addWidget(w['labels'])
        w['population'] = QCheckBox("Show population info")
        w['population'].setToolTip("Per-atom population analysis for the current orbital "
                                   "(computed in the background when first shown)")
        w['population'].toggled.connect(self.toggle_population_info)
        lay.addWidget(w['population'])
        lay.addWidget(self._separator())

        reset = QPushButton("Restore Appearance Defaults")
        reset.setToolTip("Reset these settings only; camera, lighting and data are kept")
        reset.clicked.connect(self.reset_appearance_defaults)
        lay.addWidget(reset)
        lay.addStretch()

        self._appearance_widgets = w
        self._sync_appearance_widgets()

    @staticmethod
    def _palette_icon(positive, negative):
        """A small two-colour icon for a palette entry."""
        pixmap = QPixmap(28, 14)
        painter = QPainter(pixmap)
        painter.fillRect(0, 0, 14, 14, QColor.fromRgbF(*positive))
        painter.fillRect(14, 0, 14, 14, QColor.fromRgbF(*negative))
        painter.end()
        return QIcon(pixmap)
