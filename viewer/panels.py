"""
The window's frame around the 3D view.

PanelsMixin is one part of MultiCubeVisualizer (ChemInsight3D.py),
which inherits it; its methods use the viewer's state through self.
"""
import os
import ui_theme
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QSlider,
    QPushButton, QLabel, QDockWidget, QLineEdit, QListWidget, QListWidgetItem,
    QFrame, QToolBar, QSizePolicy
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QDoubleValidator


class PanelsMixin:
    """
    The toolbar and its dropdown panels, the side panel, and the interface
    theme.
    """

    # ── Toolbar and dropdown panels ───────────────────────────────────────────

    def _separator(self):
        line = QFrame(); line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken); return line

    def create_toolbar_and_side_panel(self):
        """Top toolbar with dropdown panels + persistent left side panel."""
        self._dropdowns = {}

        # ── Top toolbar ───────────────────────────────────────────────────────
        tb = QToolBar("Main", self.main_window)
        tb.setMovable(False); tb.setFloatable(False)
        tb.setFixedHeight(48)
        tb.setStyleSheet(
            "QToolBar { background:#1e1e2e; border-bottom:2px solid #313244; spacing:2px; padding:2px; }"
        )
        self.main_window.addToolBar(Qt.TopToolBarArea, tb)

        MENUS = [
            ("  Files",      "files",      self._build_files_content,      250),
            ("  Appearance", "appearance", self._build_appearance_content, 380),
            ("  Lighting",   "lighting",   self._build_lighting_content,   330),
            ("  Camera",     "camera",     self._build_camera_content,     310),
            ("  Measure",    "measure",    self._build_measure_content,    370),
            ("  Analysis",   "analysis",   self._build_analysis_content,   290),
            ("  Export",     "export",     self._build_export_content,     330),
        ]

        BTN_STYLE = (
            "QPushButton {"
            "  color:#cdd6f4; background:transparent; border:none;"
            "  font-size:11pt; padding:4px 14px; border-radius:6px;"
            "}"
            "QPushButton:hover   { background:#313244; }"
            "QPushButton:checked { background:#89b4fa; color:#1e1e2e; font-weight:bold; }"
        )

        PANEL_STYLE = (
            "QWidget#dropdown {"
            "  background:#2a2a3e; border:1px solid #45475a;"
            "  border-top:none; border-radius:0 0 8px 8px;"
            "}"
            "QLabel { color:#cdd6f4; font-size:10pt; }"
            "QPushButton { color:#cdd6f4; background:#313244; border:1px solid #45475a;"
            "  border-radius:4px; padding:5px 8px; }"
            "QPushButton:hover { background:#45475a; }"
            "QComboBox { background:#313244; color:#cdd6f4; border:1px solid #45475a; padding:3px; }"
            "QCheckBox { color:#cdd6f4; }"
            "QRadioButton { color:#cdd6f4; }"
            "QSlider::groove:horizontal { background:#313244; height:4px; border-radius:2px; }"
            "QSlider::handle:horizontal { background:#89b4fa; width:12px; height:12px;"
            "  margin:-4px 0; border-radius:6px; }"
            "QLineEdit { background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:3px; padding:2px; }"
        )

        for label, key, builder_fn, width in MENUS:
            btn = QPushButton(label, self.main_window)
            btn.setCheckable(True)
            btn.setStyleSheet(BTN_STYLE)
            btn.setFixedHeight(40)
            btn.setMinimumWidth(110)

            # Build the dropdown panel as a child of main_window (not toolbar)
            # so it can overlap the viewport
            panel = QWidget(self.main_window)
            panel.setObjectName("dropdown")
            panel.setFixedWidth(width)
            panel.setStyleSheet(PANEL_STYLE)
            builder_fn(panel)
            panel.adjustSize()
            panel.hide()

            self._dropdowns[key] = {'btn': btn, 'panel': panel}
            btn.clicked.connect(
                lambda checked, k=key, b=btn: self._toggle_dropdown(k, None, b))
            tb.addWidget(btn)

        # Interface theme: an application preference, not a scene setting.
        spacer = QWidget(); spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        theme_btn = QPushButton("☀  Theme", self.main_window)
        theme_btn.setStyleSheet(BTN_STYLE)
        theme_btn.setFixedHeight(40)
        theme_btn.setToolTip("Switch the interface between dark and light "
                             "(the 3D background is set in Appearance)")
        theme_btn.clicked.connect(self.toggle_ui_theme)
        tb.addWidget(theme_btn)

        # ── Side dock panel ───────────────────────────────────────────────────
        side = self._build_side_panel()
        dock = QDockWidget("", self.main_window)
        dock.setWidget(side)
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        dock.setTitleBarWidget(QWidget())   # remove title bar
        self.main_window.addDockWidget(Qt.LeftDockWidgetArea, dock)

    def _connect_dropdown_action(self, button, action):
        """Dismiss action menus before opening a dialog or running an action."""
        def trigger(_checked=False):
            self._close_all_dropdowns()
            action()
        button.clicked.connect(trigger)

    def _toggle_dropdown(self, key, builder_fn, anchor_btn):
        """Show or hide the dropdown panel for the given key under anchor_btn."""
        # Close any other open dropdown first
        for k, info in list(self._dropdowns.items()):
            if k != key and info['panel'].isVisible():
                info['panel'].hide()
                info['btn'].setChecked(False)

        panel = self._dropdowns[key]['panel']
        if panel.isVisible():
            panel.hide()
            anchor_btn.setChecked(False)
        else:
            self._position_dropdown(panel, anchor_btn)
            panel.show(); panel.raise_()
            anchor_btn.setChecked(True)

    def _position_dropdown(self, panel, anchor_btn):
        """Position the dropdown panel directly below the toolbar button."""
        # Map button bottom-left to global screen coords, then to main window coords
        btn_global = anchor_btn.mapToGlobal(anchor_btn.rect().bottomLeft())
        local = self.main_window.mapFromGlobal(btn_global)
        panel.move(local)
        # Constrain so it doesn't go off-screen horizontally
        mw = self.main_window.width()
        if local.x() + panel.width() > mw:
            panel.move(mw - panel.width(), local.y())
        self._fit_dropdown_height(panel)

    def _fit_dropdown_height(self, panel):
        """A panel with a scroll body: as tall as its content, never past the window."""
        body = getattr(panel, '_scroll_body', None)
        if body is None or self.main_window is None:
            return
        available = max(200, self.main_window.height() - panel.y() - 12)
        panel.setFixedHeight(min(body.sizeHint().height() + 4, available))

    def _close_all_dropdowns(self):
        for info in self._dropdowns.values():
            info['panel'].hide()
            info['btn'].setChecked(False)

    # ── Side panel (always visible) ───────────────────────────────────────────

    def _build_side_panel(self):
        """Permanent left-side panel: cube list + isovalue slider."""
        w = QWidget(); w.setFixedWidth(220)
        w.setStyleSheet("QWidget { background: #1e1e2e; color: #cdd6f4; }")
        lay = QVBoxLayout(w); lay.setContentsMargins(6,8,6,8); lay.setSpacing(6)

        title = QLabel("CUBES")
        title.setStyleSheet("font-size:9pt;font-weight:bold;color:#89b4fa;letter-spacing:2px;")
        title.setAlignment(Qt.AlignCenter)
        lay.addWidget(title)

        self.cube_list = QListWidget()
        self.cube_list.setStyleSheet(
            "QListWidget { background:#181825; border:1px solid #313244; color:#cdd6f4; font-size:10pt; }"
            "QListWidget::item { padding:5px 4px; border-bottom:1px solid #313244; }"
            "QListWidget::item:selected { background:#89b4fa; color:#1e1e2e; font-weight:bold; }"
            "QListWidget::item:hover { background:#313244; }")
        self.cube_list.setMinimumHeight(180)
        for fname in self.cube_files:
            self.cube_list.addItem(QListWidgetItem(os.path.basename(fname)))
        if self.cube_files:
            self.cube_list.setCurrentRow(self.current_cube_index)
        self.cube_list.currentRowChanged.connect(self.switch_cube)
        lay.addWidget(self.cube_list)

        # Animation strip
        anim_frame = QFrame()
        anim_frame.setStyleSheet("QFrame{background:#181825;border:1px solid #313244;border-radius:4px;}")
        af = QVBoxLayout(anim_frame); af.setContentsMargins(6,4,6,4); af.setSpacing(3)
        self.play_btn = QPushButton("▶  Play")
        self.play_btn.setStyleSheet(
            "QPushButton{background:#313244;color:#cdd6f4;border-radius:4px;padding:4px;}"
            "QPushButton:hover{background:#45475a;}"
            "QPushButton:checked{background:#89b4fa;color:#1e1e2e;}")
        self.play_btn.setCheckable(True)
        self.play_btn.clicked.connect(self.toggle_animation)
        af.addWidget(self.play_btn)
        spf_row = QHBoxLayout()
        spf_row.addWidget(QLabel("Fast"))
        self.spf_slider = QSlider(Qt.Horizontal)
        self.spf_slider.setMinimum(1); self.spf_slider.setMaximum(50)
        self.spf_slider.setValue(int(self.anim_spf*10))
        self.spf_slider.valueChanged.connect(self.set_anim_spf)
        spf_row.addWidget(self.spf_slider)
        spf_row.addWidget(QLabel("Slow"))
        af.addLayout(spf_row)
        self.spf_label = QLabel(f"{self.anim_spf:.1f} s/fr")
        self.spf_label.setAlignment(Qt.AlignCenter)
        self.spf_label.setStyleSheet("font-size:8pt;color:#a6adc8;")
        af.addWidget(self.spf_label)
        lay.addWidget(anim_frame)

        # Separator + Isovalue
        sep = QLabel("ISOVALUE")
        sep.setStyleSheet("font-size:9pt;font-weight:bold;color:#89b4fa;letter-spacing:2px;margin-top:4px;")
        sep.setAlignment(Qt.AlignCenter)
        lay.addWidget(sep)

        iso_frame = QFrame()
        iso_frame.setStyleSheet("QFrame{background:#181825;border:1px solid #313244;border-radius:4px;}")
        iso_lay = QVBoxLayout(iso_frame); iso_lay.setContentsMargins(6,6,6,6); iso_lay.setSpacing(4)
        max_val = self._cubes_max(default=0.1)
        max_val = max(max_val, 0.001)
        self.isovalue_slider = QSlider(Qt.Horizontal)
        self.isovalue_slider.setMinimum(1)
        self.isovalue_slider.setMaximum(int(max_val*10000))
        self.isovalue_slider.setValue(int(self.current_isovalue*10000))
        self.isovalue_slider.valueChanged.connect(self._on_isovalue_slider_changed)
        self.isovalue_slider.sliderReleased.connect(self._apply_pending_isovalue)
        iso_lay.addWidget(self.isovalue_slider)
        iso_edit_row = QHBoxLayout()
        self.isovalue_edit = QLineEdit(f"{self.current_isovalue:.4f}")
        self.isovalue_edit.setStyleSheet("background:#313244;color:#cdd6f4;border:1px solid #45475a;border-radius:3px;padding:2px;")
        self.isovalue_edit.setValidator(QDoubleValidator(0.0001, max_val, 4))
        self.isovalue_edit.returnPressed.connect(lambda: self.update_isovalue(self.isovalue_edit.text()))
        iso_edit_row.addWidget(self.isovalue_edit)
        iso_lay.addLayout(iso_edit_row)
        # Metadata
        self.metadata_label = QLabel(self._cube_metadata_text())
        self.metadata_label.setWordWrap(True)
        self.metadata_label.setStyleSheet("font-family:monospace;font-size:7pt;color:#a6adc8;margin-top:4px;")
        iso_lay.addWidget(self.metadata_label)
        weight_row = QHBoxLayout()
        weight_label = QLabel("Encloses as:")
        weight_row.addWidget(weight_label)
        self.iso_weight_combo = QComboBox()
        for text, weight in (("Auto", None), ("Orbital (ψ²)", 'orbital'), ("Density (|ρ|)", 'density')):
            self.iso_weight_combo.addItem(text, weight)
        self.iso_weight_combo.setToolTip(
            "How the \"Encloses\" share is measured. Auto treats grids with no negative "
            "values as densities, so choose Orbital for a one-signed orbital (e.g. 1s).")
        self.iso_weight_combo.currentIndexChanged.connect(
            lambda i: self.cubes and self.set_iso_weight(self.current_cube_index,
                                                         self.iso_weight_combo.itemData(i)))
        weight_row.addWidget(self.iso_weight_combo, 1)
        iso_lay.addLayout(weight_row)
        # Hidden for now; delete these two lines to show "Encloses as" again.
        weight_label.setVisible(False)
        self.iso_weight_combo.setVisible(False)
        self.source_details_btn = QPushButton("Show Basis / Coeff Tables")
        self.source_details_btn.setEnabled(False)
        self.source_details_btn.clicked.connect(self.show_source_details_dialog)
        iso_lay.addWidget(self.source_details_btn)
        self.bond_orders_btn = QPushButton("Bond Orders…")
        self.bond_orders_btn.setEnabled(False)
        self.bond_orders_btn.setToolTip("Bond indices (Mayer in the AO basis; Wiberg and "
                                        "Nalewajski–Mrozek in the NAO basis of NBO sources) "
                                        "from the wavefunction this cube was computed from")
        self.bond_orders_btn.clicked.connect(self.show_bond_orders_dialog)
        iso_lay.addWidget(self.bond_orders_btn)
        self.surface_map_btn = QPushButton("Colour Surface by Cube…")
        self.surface_map_btn.setToolTip(
            "Colour this cube's isosurface by another cube's values on it, e.g. a "
            "density surface by electrostatic potential, or an NCI surface by sign(λ₂)ρ")
        self.surface_map_btn.clicked.connect(self.show_surface_map_dialog)
        self.surface_map_btn.setVisible(False)   # hidden for now; delete this line to show it again
        iso_lay.addWidget(self.surface_map_btn)
        lay.addWidget(iso_frame)

        lay.addStretch()
        return w

    # ── Interface theme ───────────────────────────────────────────────────────

    def toggle_ui_theme(self):
        """
        Switch the Qt interface between dark and light. This is an interface
        preference only: the 3D background is a scene setting (Appearance >
        Background, saved with sessions) and is left as it is.
        """
        self.ui_theme = ui_theme.LIGHT if self.ui_theme == ui_theme.DARK else ui_theme.DARK
        if self._theme_manager is None:
            self._theme_manager = ui_theme.ThemeManager(QApplication.instance())
        self._theme_manager.set_theme(self.ui_theme)

    def _ui_color(self, dark_hex):
        """A dark-palette colour as the current interface theme shows it."""
        return ui_theme.color(dark_hex, self.ui_theme)
