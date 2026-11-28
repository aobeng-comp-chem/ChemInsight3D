"""Analysis windows opened from the viewer: 2D contour slices, radial density
profiles and the basis / coefficient tables."""
import numpy as np
import os
from path_utils import default_dir as _default_dir, remember_dir as _remember_dir
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QSlider, QCheckBox, QPushButton,
    QLabel, QFileDialog, QListWidget, QListWidgetItem, QMessageBox, QButtonGroup,
    QRadioButton, QGroupBox, QSpinBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QGridLayout, QAbstractItemView, QTableWidget, QTableWidgetItem, QTabWidget,
    QHeaderView, QPlainTextEdit, QColorDialog
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QBrush, QFont
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from rendering import contour as contour_plot
import grid_utils
from elements import ELEMENT_DATA
from ui_common import _SyncedTableWidget
from source_details import _population_report_text


# ── 2D Contour Viewer ─────────────────────────────────────────────────────────
#
# Contour lines (no filled background) of one or more cubes on a common slice
# plane, styled for figures: each cube has its own positive and negative
# colours and line style (e.g. a ligand orbital solid red/blue and a metal
# orbital dashed green/orange), levels at +/-base * 2**n, and the molecule
# drawn as sticks split between a metal and a ligand colour. The level, slice
# and stick rules are in contour_plot.py.

# Default (positive colour, negative colour, line style) for each overlaid cube
_CONTOUR_STYLES = [
    ("#b2182b", "#4393c3", "solid"),    # red / blue
    ("#1b9e77", "#d95f02", "dashed"),   # green / orange
    ("#7b4fa6", "#e6842a", "solid"),    # purple / orange
    ("#17becf", "#e377c2", "dashed"),   # cyan / pink
    ("#8c564b", "#2ca02c", "solid"),    # brown / green
    ("#f7b731", "#a29bfe", "dashed"),   # yellow / lavender
]

_LINE_STYLES = [("Solid", "solid"), ("Dashed", "dashed"), ("Dotted", "dotted"),
                ("Dash-dot", "dashdot")]

_MOLECULE_MODES = [("Sticks in plane", "sticks"), ("All bonds (projected)", "sticks_all"),
                   ("Atom centres", "centres"), ("None", "none")]

_METAL_STICK_COLOR = "gold"
_LIGAND_STICK_COLOR = "lightgreen"

_PLANE_NORMAL_AXIS = {"XY": 2, "XZ": 1, "YZ": 0}
_PLANE_AXES = {"XY": (0, 1), "XZ": (0, 2), "YZ": (1, 2)}

_FIGURE_FORMATS = (("PNG Image", "png"), ("PDF Document", "pdf"), ("SVG Image", "svg"))


_BOHR_TO_ANG = 0.529177   # bohr → Å


def _prompt_figure_save_path(parent, title, default_name):
    """
    Ask for a PNG/PDF/SVG destination for a matplotlib figure.

    Returns the chosen path, with the selected filter's extension added when
    the name has none of the known ones, or None when the dialog was cancelled.
    """
    dialog = QFileDialog(parent, title)
    dialog.setOption(QFileDialog.DontUseNativeDialog)
    dialog.setDirectory(_default_dir())
    dialog.setAcceptMode(QFileDialog.AcceptSave)
    dialog.setFileMode(QFileDialog.AnyFile)
    dialog.setNameFilter(";;".join(f"{label} (*.{ext})" for label, ext in _FIGURE_FORMATS))
    dialog.selectFile(default_name)
    if not dialog.exec_():
        return None
    path = dialog.selectedFiles()[0]
    _remember_dir(path)
    known = [ext for _, ext in _FIGURE_FORMATS]
    if os.path.splitext(path)[1].lower().lstrip(".") not in known:
        chosen = dialog.selectedNameFilter()
        path += "." + next((ext for ext in known if f"*.{ext}" in chosen), "png")
    return path


def _save_figure_to_path(parent, fig, path, facecolor, dpi=150, transparent=False,
                         pad_inches=0.1):
    """Write *fig* (transparent: no background at all), reporting either way."""
    colours = {} if transparent else {"facecolor": facecolor, "edgecolor": "none"}
    try:
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches,
                    transparent=transparent, **colours)
        QMessageBox.information(parent, "Saved", f"Saved to:\n{path}")
    except Exception as e:
        QMessageBox.critical(parent, "Save Error", str(e))


class ContourViewerDialog(QDialog):
    """
    Non-modal 2D contour slice viewer for figures.

    Draws the contour lines of one or more cubes on one slice plane. The
    slice is chosen on the first selected cube's grid and the other cubes are
    cut at the same coordinate. Each cube has its own positive and negative
    colours, line style and optional sign flip ("Cube style" edits the
    highlighted cube).

    Controls
    --------
    Plane      : XY / XZ / YZ
    Position   : slider along the slice normal; Auto picks the slice through
                 the largest values of the selected cubes
    View       : half-width of the shown square in Å (Whole grid = all of it)
    Levels     : geometric (base * ratio**n) or linear (max/count .. max),
                 in cube units or relative to each cube's largest |value| on
                 the slice
    Molecule   : sticks of the bonds in the plane (split metal / ligand
                 colours), all bonds projected, atom centres, or nothing
    Clean      : no axes, ticks, title or frame, for figures
    Save       : dark or white background PNG / PDF / SVG at 300 dpi,
                 optionally transparent
    """

    DARK = (
        "QDialog  { background:#1e1e2e; color:#cdd6f4; }"
        "QLabel   { color:#cdd6f4; }"
        "QGroupBox{ color:#89b4fa; border:1px solid #313244; border-radius:4px;"
        "           margin-top:6px; padding-top:8px; }"
        "QGroupBox::title{ subcontrol-origin:margin; left:8px; color:#89b4fa; }"
        "QRadioButton{ color:#cdd6f4; }"
        "QCheckBox   { color:#cdd6f4; }"
        "QPushButton { background:#313244; color:#cdd6f4; border:1px solid #45475a;"
        "              border-radius:4px; padding:5px 10px; }"
        "QPushButton:hover { background:#45475a; }"
        "QComboBox  { background:#313244; color:#cdd6f4; border:1px solid #45475a;"
        "             padding:3px; }"
        "QSlider::groove:horizontal { background:#313244; height:4px; border-radius:2px; }"
        "QSlider::handle:horizontal { background:#89b4fa; width:12px; height:12px;"
        "                             margin:-4px 0; border-radius:6px; }"
        "QSpinBox, QDoubleSpinBox { background:#313244; color:#cdd6f4;"
        "                           border:1px solid #45475a; border-radius:3px; padding:2px; }"
    )

    SAVE_DPI = 300

    def __init__(self, visualizer, parent=None):
        super().__init__(parent)
        self.vis = visualizer

        self.setWindowTitle("2D Contour Viewer")
        self.setMinimumSize(760, 720)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.setStyleSheet(self.DARK)

        # ── internal state ────────────────────────────────────────────────
        self._plane       = "XZ"
        self._pos_frac    = 0.5
        self._spacing     = "geometric"   # contour_plot.LEVEL_SPACINGS
        self._level_value = 0.03          # geometric: smallest level; linear: largest
        self._ratio       = 2.0
        self._n_levels    = 6
        self._relative    = False         # levels as fractions of each slice's max |value|
        self._linewidth   = 1.2
        self._half_width  = 0.0           # Å; 0 shows the whole grid
        self._styles      = {}            # cube id -> {'pos', 'neg', 'linestyle', 'flip'}
        self.last_skipped = []            # selected cubes whose grid misses the plane

        # ── matplotlib figure: fixed axes, no colorbar ────────────────────
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        self._fig = plt.Figure(figsize=(5.5, 5), dpi=100, facecolor="#1e1e2e")
        self._ax  = self._fig.add_axes([0.08, 0.08, 0.88, 0.84])
        self._canvas = FigureCanvas(self._fig)
        self._canvas.setMinimumHeight(360)

        self._nav = NavigationToolbar(self._canvas, self)
        self._nav.setStyleSheet(
            "QToolBar { background:#2a2a3e; border:1px solid #313244; }"
            "QToolButton { color:#cdd6f4; background:transparent; border-radius:3px; padding:2px; }"
            "QToolButton:hover { background:#45475a; }"
        )
        root.addWidget(self._nav)
        root.addWidget(self._canvas, stretch=1)

        # ── row 1: plane / position / view ───────────────────────────────
        c1 = QHBoxLayout(); c1.setSpacing(8)

        pg = QGroupBox("Plane")
        pl = QHBoxLayout(pg); pl.setContentsMargins(6, 4, 6, 4)
        self._plane_grp = QButtonGroup(self)
        for name in ("XY", "XZ", "YZ"):
            rb = QRadioButton(name)
            rb.setChecked(name == self._plane)
            self._plane_grp.addButton(rb)
            pl.addWidget(rb)
        self._plane_grp.buttonClicked.connect(
            lambda b: self._set("_plane", b.text()))
        c1.addWidget(pg)

        sg = QGroupBox("Slice position")
        sl = QHBoxLayout(sg); sl.setContentsMargins(6, 4, 6, 4)
        self._pos_slider = QSlider(Qt.Horizontal)
        self._pos_slider.setMinimum(0); self._pos_slider.setMaximum(1000)
        self._pos_slider.setValue(500); self._pos_slider.setMinimumWidth(120)
        self._pos_lbl = QLabel("50.0 %"); self._pos_lbl.setFixedWidth(50)
        self._pos_slider.valueChanged.connect(self._on_pos_changed)
        auto_btn = QPushButton("Auto")
        auto_btn.setToolTip("Move to the slice through the largest values of the selected cubes")
        auto_btn.clicked.connect(self.auto_slice)
        sl.addWidget(self._pos_slider); sl.addWidget(self._pos_lbl); sl.addWidget(auto_btn)
        c1.addWidget(sg, stretch=1)

        vg = QGroupBox("View")
        vl = QHBoxLayout(vg); vl.setContentsMargins(6, 4, 6, 4)
        vl.addWidget(QLabel("Half-width:"))
        self._half_spin = QDoubleSpinBox()
        self._half_spin.setRange(0.0, 100.0); self._half_spin.setDecimals(1)
        self._half_spin.setSingleStep(0.5); self._half_spin.setSuffix(" Å")
        self._half_spin.setSpecialValueText("Whole grid")
        self._half_spin.setValue(self._half_width)
        self._half_spin.valueChanged.connect(lambda v: self._set("_half_width", v))
        vl.addWidget(self._half_spin)
        c1.addWidget(vg)
        root.addLayout(c1)

        # ── row 2: contour levels / molecule and output options ──────────
        c2 = QHBoxLayout(); c2.setSpacing(8)

        lg = QGroupBox("Contour levels")
        ll = QGridLayout(lg); ll.setContentsMargins(6, 4, 6, 4)
        ll.addWidget(QLabel("Spacing:"), 0, 0)
        self._spacing_combo = QComboBox()
        self._spacing_combo.addItem("Geometric (base × ratioⁿ)", "geometric")
        self._spacing_combo.addItem("Linear (max/n … max)", "linear")
        self._spacing_combo.currentIndexChanged.connect(self._on_spacing_changed)
        ll.addWidget(self._spacing_combo, 0, 1)
        ll.addWidget(QLabel("Count:"), 0, 2)
        self._nlev_spin = QSpinBox()
        self._nlev_spin.setRange(1, 30); self._nlev_spin.setValue(self._n_levels)
        self._nlev_spin.valueChanged.connect(lambda v: self._set("_n_levels", v))
        ll.addWidget(self._nlev_spin, 0, 3)
        self._value_lbl = QLabel("Base:")
        ll.addWidget(self._value_lbl, 1, 0)
        self._value_spin = QDoubleSpinBox()
        self._value_spin.setRange(0.0001, 100.0); self._value_spin.setDecimals(4)
        self._value_spin.setSingleStep(0.01); self._value_spin.setValue(self._level_value)
        self._value_spin.valueChanged.connect(lambda v: self._set("_level_value", v))
        ll.addWidget(self._value_spin, 1, 1)
        ll.addWidget(QLabel("Ratio:"), 1, 2)
        self._ratio_spin = QDoubleSpinBox()
        self._ratio_spin.setRange(1.05, 10.0); self._ratio_spin.setDecimals(2)
        self._ratio_spin.setSingleStep(0.1); self._ratio_spin.setValue(self._ratio)
        self._ratio_spin.valueChanged.connect(lambda v: self._set("_ratio", v))
        ll.addWidget(self._ratio_spin, 1, 3)
        self._relative_chk = QCheckBox("Relative to slice max")
        self._relative_chk.setToolTip("Levels are fractions of each cube's largest |value| "
                                      "on this slice instead of cube values")
        self._relative_chk.toggled.connect(lambda v: self._set("_relative", v))
        ll.addWidget(self._relative_chk, 2, 0, 1, 2)
        ll.addWidget(QLabel("Width:"), 2, 2)
        self._lw_spin = QDoubleSpinBox()
        self._lw_spin.setRange(0.3, 5.0); self._lw_spin.setDecimals(1)
        self._lw_spin.setSingleStep(0.1); self._lw_spin.setValue(self._linewidth)
        self._lw_spin.valueChanged.connect(lambda v: self._set("_linewidth", v))
        ll.addWidget(self._lw_spin, 2, 3)
        c2.addWidget(lg, stretch=2)

        og = QGroupBox("Molecule and output")
        ol = QGridLayout(og); ol.setContentsMargins(6, 4, 6, 4)
        ol.addWidget(QLabel("Molecule:"), 0, 0)
        self._mol_combo = QComboBox()
        for label, mode in _MOLECULE_MODES:
            self._mol_combo.addItem(label, mode)
        self._mol_combo.setToolTip("Sticks are split at the bond midpoint: gold on the "
                                   "metal side, light green on the ligand side")
        self._mol_combo.currentIndexChanged.connect(lambda _: self._redraw())
        ol.addWidget(self._mol_combo, 0, 1, 1, 2)
        self._legend_chk = QCheckBox("Legend")
        self._clean_chk = QCheckBox("Clean (no axes)")
        self._clean_chk.setToolTip("Hide axes, ticks, title and frame, leaving the "
                                   "contours and the molecule")
        self._transparent_chk = QCheckBox("Transparent save")
        for chk in (self._legend_chk, self._clean_chk):
            chk.stateChanged.connect(lambda _: self._redraw())
        ol.addWidget(self._legend_chk, 1, 0)
        ol.addWidget(self._clean_chk, 1, 1)
        ol.addWidget(self._transparent_chk, 1, 2)
        c2.addWidget(og, stretch=1)
        root.addLayout(c2)

        # ── row 3: cube list / cube style / save ─────────────────────────
        c3 = QHBoxLayout(); c3.setSpacing(8)

        cubeg = QGroupBox("Cubes  (Ctrl/Shift to overlay multiple)")
        cubel = QVBoxLayout(cubeg); cubel.setContentsMargins(4, 4, 4, 4); cubel.setSpacing(3)
        self._cube_list = QListWidget()
        self._cube_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._cube_list.setFixedHeight(80)
        self._cube_list.setStyleSheet(
            "QListWidget { background:#181825; border:1px solid #313244;"
            "              color:#cdd6f4; font-size:9pt; }"
            "QListWidget::item { padding:2px 4px; }"
            "QListWidget::item:selected { background:#89b4fa; color:#1e1e2e; }"
            "QListWidget::item:hover    { background:#313244; }"
        )
        self._populate_cube_list()
        self._cube_list.itemSelectionChanged.connect(self._redraw)
        self._cube_list.currentRowChanged.connect(lambda _: self._sync_style_widgets())
        cubel.addWidget(self._cube_list)
        qs = QHBoxLayout(); qs.setSpacing(4)
        ab = QPushButton("All");  ab.setFixedHeight(22)
        nb = QPushButton("None"); nb.setFixedHeight(22)
        ab.clicked.connect(self._cube_list.selectAll)
        nb.clicked.connect(self._cube_list.clearSelection)
        qs.addWidget(ab); qs.addWidget(nb); qs.addStretch()
        cubel.addLayout(qs)
        c3.addWidget(cubeg, stretch=2)

        styg = QGroupBox("Cube style")
        stl = QGridLayout(styg); stl.setContentsMargins(6, 4, 6, 4)
        self._style_name = QLabel("—")
        stl.addWidget(self._style_name, 0, 0, 1, 3)
        stl.addWidget(QLabel("Colours:"), 1, 0)
        self._pos_btn = QPushButton("+")
        self._neg_btn = QPushButton("−")
        self._pos_btn.setToolTip("Colour of the positive contours")
        self._neg_btn.setToolTip("Colour of the negative contours")
        self._pos_btn.clicked.connect(lambda: self._pick_colour("pos"))
        self._neg_btn.clicked.connect(lambda: self._pick_colour("neg"))
        stl.addWidget(self._pos_btn, 1, 1); stl.addWidget(self._neg_btn, 1, 2)
        stl.addWidget(QLabel("Line:"), 2, 0)
        self._ls_combo = QComboBox()
        for label, ls in _LINE_STYLES:
            self._ls_combo.addItem(label, ls)
        self._ls_combo.currentIndexChanged.connect(
            lambda _: self._edit_style(linestyle=self._ls_combo.currentData()))
        stl.addWidget(self._ls_combo, 2, 1, 1, 2)
        self._flip_chk = QCheckBox("Flip sign")
        self._flip_chk.setToolTip("Multiply this cube by −1 (an orbital's overall sign is arbitrary)")
        self._flip_chk.toggled.connect(lambda v: self._edit_style(flip=v))
        stl.addWidget(self._flip_chk, 3, 0, 1, 3)
        c3.addWidget(styg, stretch=1)

        sv = QVBoxLayout(); sv.setSpacing(4)
        for label, white in [("💾 Save (dark)", False), ("💾 Save (white)", True)]:
            b = QPushButton(label); b.setFixedHeight(30)
            b.clicked.connect(lambda _, w=white: self._save_figure(w))
            sv.addWidget(b)
        sv.addStretch()
        c3.addLayout(sv)
        root.addLayout(c3)

        self._redraw()

    # ── helpers ───────────────────────────────────────────────────────────

    def _set(self, attr, value):
        """Set a state attribute and trigger a redraw."""
        setattr(self, attr, value)
        self._redraw()

    def _on_pos_changed(self, val):
        self._pos_frac = val / 1000.0
        self._pos_lbl.setText(f"{self._pos_frac*100:.1f} %")
        self._redraw()

    def _on_spacing_changed(self, _):
        self._spacing = self._spacing_combo.currentData()
        geometric = self._spacing == "geometric"
        self._value_lbl.setText("Base:" if geometric else "Max:")
        self._ratio_spin.setEnabled(geometric)
        self._redraw()

    def _populate_cube_list(self):
        """Rebuild cube list, preserving previously-selected names."""
        self._cube_list.blockSignals(True)
        prev = {self._cube_list.item(r).text()
                for r in range(self._cube_list.count())
                if self._cube_list.item(r).isSelected()}
        self._cube_list.clear()
        for f in self.vis.cube_files:
            self._cube_list.addItem(QListWidgetItem(os.path.basename(f)))
        any_sel = False
        for r in range(self._cube_list.count()):
            if self._cube_list.item(r).text() in prev:
                self._cube_list.item(r).setSelected(True); any_sel = True
        if not any_sel and self._cube_list.count() > 0:
            row = min(self.vis.current_cube_index, self._cube_list.count()-1)
            self._cube_list.item(row).setSelected(True)
            self._cube_list.setCurrentRow(row)
        self._cube_list.blockSignals(False)

    # Keep old alias so showEvent / callers still work
    def _populate_cube_combo(self):
        self._populate_cube_list()

    def _selected_indices(self):
        return [r for r in range(self._cube_list.count())
                if self._cube_list.item(r).isSelected()
                and r < len(self.vis.cubes)]

    # ── per-cube styles ───────────────────────────────────────────────────

    def _style_key(self, idx):
        return self.vis.cubes[idx].get('id') or idx

    def style_for(self, idx):
        """
        The style of cube idx, created on first use from the first default
        whose colours no other selected cube uses (so overlaid cubes differ).
        """
        key = self._style_key(idx)
        if key not in self._styles:
            used = {(self._styles[k]['pos'], self._styles[k]['neg'])
                    for k in (self._style_key(i) for i in self._selected_indices())
                    if k in self._styles}
            pos, neg, ls = next((s for s in _CONTOUR_STYLES if s[:2] not in used),
                                _CONTOUR_STYLES[len(self._styles) % len(_CONTOUR_STYLES)])
            self._styles[key] = {'pos': pos, 'neg': neg, 'linestyle': ls, 'flip': False}
        return self._styles[key]

    def _style_target(self):
        """The cube "Cube style" edits: the highlighted row, else the first selected one."""
        row = self._cube_list.currentRow()
        if 0 <= row < len(self.vis.cubes):
            return row
        sel = self._selected_indices()
        return sel[0] if sel else None

    def _edit_style(self, **changes):
        idx = self._style_target()
        if idx is None:
            return
        style = self.style_for(idx)
        if all(style.get(k) == v for k, v in changes.items()):
            return
        style.update(changes)
        self._redraw()

    def _pick_colour(self, which):
        idx = self._style_target()
        if idx is None:
            return
        style = self.style_for(idx)
        title = "Positive contour colour" if which == "pos" else "Negative contour colour"
        chosen = QColorDialog.getColor(QColor(style[which]), self, title)
        if chosen.isValid():
            self._edit_style(**{which: chosen.name()})

    def _sync_style_widgets(self):
        idx = self._style_target()
        enabled = idx is not None
        for w in (self._pos_btn, self._neg_btn, self._ls_combo, self._flip_chk):
            w.setEnabled(enabled)
        if not enabled:
            self._style_name.setText("—")
            return
        style = self.style_for(idx)
        self._style_name.setText(os.path.basename(self.vis.cube_files[idx]))
        for btn, colour in ((self._pos_btn, style['pos']), (self._neg_btn, style['neg'])):
            text = "#1e1e2e" if QColor(colour).lightness() > 140 else "#ffffff"
            btn.setStyleSheet(f"QPushButton {{ background:{colour}; color:{text};"
                              f" border:1px solid #45475a; border-radius:4px; padding:4px 10px; }}")
        for w in (self._ls_combo, self._flip_chk):
            w.blockSignals(True)
        self._ls_combo.setCurrentIndex(max(0, self._ls_combo.findData(style['linestyle'])))
        self._flip_chk.setChecked(style['flip'])
        for w in (self._ls_combo, self._flip_chk):
            w.blockSignals(False)

    def _refresh_list_colours(self):
        """Show each styled cube's positive colour in the list."""
        for r in range(self._cube_list.count()):
            key = self._style_key(r) if r < len(self.vis.cubes) else None
            if key in self._styles:
                self._cube_list.item(r).setForeground(QBrush(QColor(self._styles[key]['pos'])))
            else:
                self._cube_list.item(r).setData(Qt.ForegroundRole, None)   # the list's text colour

    # ── slice extraction ──────────────────────────────────────────────────

    @staticmethod
    def _bohr_to_display(cube):
        return _BOHR_TO_ANG if cube['unit_bohr'] else 1.0

    def _slice_index(self, cube, coord=None):
        """
        Index of the slice along the plane normal: from the position slider,
        or (coord in Å given) the slice nearest that coordinate, None when
        coord is off this cube's grid by more than half a step.
        """
        axis = _PLANE_NORMAL_AXIS[self._plane]
        n = int(cube['dimensions'][axis])
        if coord is None:
            return max(0, min(n - 1, int(round(self._pos_frac * (n - 1)))))
        step = float(cube['spacing'][axis])
        i = int(round((coord / self._bohr_to_display(cube) - float(cube['origin'][axis])) / step))
        return i if 0 <= i < n else None

    def _plane_coordinate(self, cube, index):
        axis = _PLANE_NORMAL_AXIS[self._plane]
        return ((float(cube['origin'][axis]) + index * float(cube['spacing'][axis]))
                * self._bohr_to_display(cube))

    def _extract_slice(self, cube, index):
        """(X, Y, values) on slice index, X and Y in Å, values shaped like X."""
        normal = _PLANE_NORMAL_AXIS[self._plane]
        a, b = _PLANE_AXES[self._plane]
        b2a = self._bohr_to_display(cube)
        dims, origin, spacing = cube['dimensions'], cube['origin'], cube['spacing']
        x = (float(origin[a]) + np.arange(dims[a]) * float(spacing[a])) * b2a
        y = (float(origin[b]) + np.arange(dims[b]) * float(spacing[b])) * b2a
        values = np.take(np.asarray(cube['data']), index, axis=normal).T   # (len(y), len(x))
        X, Y = np.meshgrid(x, y)
        return X, Y, values.astype(np.float64)

    def auto_slice(self):
        """Move the slider to the slice through the largest values of the selected cubes."""
        sel = self._selected_indices()
        if not sel:
            return
        first = self.vis.cubes[sel[0]]
        volumes = [np.asarray(self.vis.cubes[i]['data']) for i in sel
                   if grid_utils.grid_mismatch(first, self.vis.cubes[i]) is None]
        axis = _PLANE_NORMAL_AXIS[self._plane]
        index = contour_plot.best_slice_index(volumes, axis)
        n = int(first['dimensions'][axis])
        self._pos_slider.setValue(int(round(1000 * index / (n - 1))) if n > 1 else 0)

    # ── drawing ───────────────────────────────────────────────────────────

    def _levels_for(self, values):
        base = contour_plot.contour_levels(self._spacing, self._level_value,
                                           self._n_levels, self._ratio)
        if self._relative:
            base = base * float(np.abs(values).max())
        return contour_plot.signed_levels(base, float(values.min()), float(values.max()))

    def _draw_molecule(self, cube, coord):
        mode = self._mol_combo.currentData()
        if mode == "none":
            return
        ax = self._ax
        normal = _PLANE_NORMAL_AXIS[self._plane]
        a, b = _PLANE_AXES[self._plane]
        b2a = self._bohr_to_display(cube)
        if mode == "centres":
            for pos in cube['coordinates']:
                p = np.asarray(pos, dtype=float) * b2a
                ax.plot(p[a], p[b], "o", ms=7, mfc="#2ca02c", mec="white", mew=1.3, zorder=50)
            return
        # Atoms count as on the plane within one grid step (at least 0.3 Å),
        # since the slice sits on a grid point and the nucleus may not.
        tol = (np.inf if mode == "sticks_all"
               else max(0.3, abs(float(cube['spacing'][normal])) * b2a))
        for p1, p2, an1, an2 in contour_plot.plane_bonds(cube.get('bonds') or [], normal,
                                                         coord, tol, scale=b2a):
            for start, end, colour in contour_plot.split_stick(
                    p1, p2, an1, an2, _METAL_STICK_COLOR, _LIGAND_STICK_COLOR):
                ax.plot([start[a], end[a]], [start[b], end[b]], color=colour,
                        linewidth=2.5 * self._linewidth, solid_capstyle="butt", zorder=30)

    def _redraw(self, *_):
        sel = self._selected_indices()
        ax = self._ax
        ax.cla()

        # ── dark background styling ───────────────────────────────────────
        self._fig.patch.set_facecolor("#1e1e2e")
        ax.set_facecolor("#1e1e2e")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(colors="#a6adc8", labelsize=8)
        ax.xaxis.label.set_color("#cdd6f4")
        ax.yaxis.label.set_color("#cdd6f4")
        ax.title.set_color("#cdd6f4")
        self._sync_style_widgets()
        if not sel:
            self._canvas.draw_idle()
            return

        first = self.vis.cubes[sel[0]]
        index0 = self._slice_index(first)
        coord = self._plane_coordinate(first, index0)
        legend_handles, self.last_skipped = [], []
        X0 = Y0 = None
        for k, cube_idx in enumerate(sel):
            cube = self.vis.cubes[cube_idx]
            name = os.path.basename(self.vis.cube_files[cube_idx])
            index = index0 if k == 0 else self._slice_index(cube, coord)
            if index is None:
                self.last_skipped.append(name)
                continue
            X, Y, values = self._extract_slice(cube, index)
            if k == 0:
                X0, Y0 = X, Y
            style = self.style_for(cube_idx)
            if style['flip']:
                values = -values
            positive, negative = self._levels_for(values)
            for levels, colour in ((positive, style['pos']), (negative, style['neg'])):
                if levels.size:
                    ax.contour(X, Y, values, levels=levels, colors=colour,
                               linestyles=style['linestyle'], linewidths=self._linewidth,
                               zorder=10 + k)
            for colour, sign in ((style['pos'], "+"), (style['neg'], "−")):
                legend_handles.append(mlines.Line2D(
                    [], [], color=colour, linestyle=style['linestyle'],
                    linewidth=self._linewidth + 0.4, label=f"{name} ({sign})"))

        self._draw_molecule(first, coord)

        if self._legend_chk.isChecked() and legend_handles:
            ax.legend(handles=legend_handles, fontsize=6, loc="upper right",
                      framealpha=0.75, edgecolor="#45475a", facecolor="#181825",
                      labelcolor="#cdd6f4", ncol=max(1, len(legend_handles) // 2))

        # ── axes: a square around the grid centre ─────────────────────────
        cx = (X0.min() + X0.max()) / 2.0
        cy = (Y0.min() + Y0.max()) / 2.0
        half = self._half_width or max(X0.max() - X0.min(), Y0.max() - Y0.min()) / 2.0
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")

        a, b = _PLANE_AXES[self._plane]
        normal = _PLANE_NORMAL_AXIS[self._plane]
        if self._clean_chk.isChecked():
            ax.set_axis_off()
        else:
            ax.set_xlabel(f"{'XYZ'[a]} (Å)", fontsize=9, color="#cdd6f4")
            ax.set_ylabel(f"{'XYZ'[b]} (Å)", fontsize=9, color="#cdd6f4")
            n = int(first['dimensions'][normal])
            title = (os.path.basename(self.vis.cube_files[sel[0]]) if len(sel) == 1
                     else f"{len(sel)} cubes overlaid")
            title += (f"  —  {self._plane} plane  |  {'XYZ'[normal]} = {coord:.3f} Å"
                      f"  (slice {index0 + 1}/{n})")
            if self.last_skipped:
                title += "\nnot on this plane: " + ", ".join(self.last_skipped)
            ax.set_title(title, fontsize=8, color="#cdd6f4", pad=5)

        self._refresh_list_colours()
        self._canvas.draw_idle()

    # ── save ─────────────────────────────────────────────────────────────

    def _apply_print_style(self):
        """Recolour the axes for a white print background."""
        self._fig.patch.set_facecolor("white")
        self._ax.set_facecolor("white")
        for spine in self._ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#333333")
        self._ax.tick_params(colors="black", labelsize=8)
        self._ax.xaxis.label.set_color("black")
        self._ax.yaxis.label.set_color("black")
        self._ax.title.set_color("black")
        for lbl in (self._ax.get_xticklabels() + self._ax.get_yticklabels()):
            lbl.set_color("black")
        leg = self._ax.get_legend()
        if leg:
            for txt in leg.get_texts():
                txt.set_color("black")
            leg.get_frame().set_facecolor("white")
            leg.get_frame().set_edgecolor("#aaaaaa")

    def _restore_dark_style(self, fig_fc, ax_fc, spine_colors):
        """Undo _apply_print_style, restoring the on-screen dark theme."""
        self._fig.patch.set_facecolor(fig_fc)
        self._ax.set_facecolor(ax_fc)
        for key, col in spine_colors.items():
            self._ax.spines[key].set_edgecolor(col)
            self._ax.spines[key].set_visible(False)
        self._ax.tick_params(colors="#a6adc8", labelsize=8)
        self._ax.xaxis.label.set_color("#cdd6f4")
        self._ax.yaxis.label.set_color("#cdd6f4")
        self._ax.title.set_color("#cdd6f4")
        for lbl in (self._ax.get_xticklabels() + self._ax.get_yticklabels()):
            lbl.set_color("#a6adc8")
        leg = self._ax.get_legend()
        if leg:
            for txt in leg.get_texts():
                txt.set_color("#cdd6f4")
            leg.get_frame().set_facecolor("#181825")
            leg.get_frame().set_edgecolor("#45475a")

    def _save_figure(self, white_bg=False):
        path = _prompt_figure_save_path(
            self, "Save Contour Plot",
            "contour_white.png" if white_bg else "contour_dark.png")
        if path is None:
            return
        self.save_to(path, white_bg)

    def save_to(self, path, white_bg=False):
        """Write the plot to path (format from its extension) at SAVE_DPI."""
        options = dict(dpi=self.SAVE_DPI, transparent=self._transparent_chk.isChecked(),
                       pad_inches=0.02 if self._clean_chk.isChecked() else 0.1)
        self._canvas.draw()

        if not white_bg:
            _save_figure_to_path(self, self._fig, path, self._fig.get_facecolor(), **options)
            return

        # Snapshot dark colours, apply white, save, restore
        fig_fc = self._fig.get_facecolor()
        ax_fc = self._ax.get_facecolor()
        ax_sp = {k: s.get_edgecolor() for k, s in self._ax.spines.items()}
        try:
            self._apply_print_style()
            self._canvas.draw()
            _save_figure_to_path(self, self._fig, path, "white", **options)
        finally:
            self._restore_dark_style(fig_fc, ax_fc, ax_sp)
            self._canvas.draw_idle()

    def showEvent(self, event):
        self._populate_cube_list()
        self._redraw()
        super().showEvent(event)


# ── Radial Density Viewer ─────────────────────────────────────────────────────
#
# Reproduces the standalone script approach:
#   * Sample psi along the axis through a chosen atom (x=x0, y=y0)
#   * Optionally PCHIP-interpolate the raw 1D slice for a smooth curve
#   * Plot D(r) = psi^2 * r^2  (or plain psi^2 / psi) vs distance in Ang
#   * Crimson fill + line, clean axes -- publication-ready

class RadialDensityDialog(QDialog):
    """
    Non-modal dialog: radial density profile along the axis through a chosen
    atom, matching the standalone plotting script exactly.

    Controls
    --------
    Cube         : which loaded cube to analyse
    Centre atom  : 1-based atom index used as the axial origin
    Axis         : X / Y / Z axis to sample along
    Plot mode    : D(r) = psi2*r2  |  psi2(r)  |  psi(r)
    PCHIP smooth : spline interpolation (800-point fine grid)
    Mark peaks   : show local maxima with x markers
    Peak thresh  : minimum D value to count as a peak
    Save         : dark or white background PNG / PDF
    """

    DARK = (
        "QDialog  { background:#1e1e2e; color:#cdd6f4; }"
        "QLabel   { color:#cdd6f4; }"
        "QGroupBox{ color:#89b4fa; border:1px solid #313244; border-radius:4px;"
        "           margin-top:6px; padding-top:8px; }"
        "QGroupBox::title{ subcontrol-origin:margin; left:8px; color:#89b4fa; }"
        "QRadioButton{ color:#cdd6f4; }"
        "QCheckBox   { color:#cdd6f4; }"
        "QPushButton { background:#313244; color:#cdd6f4; border:1px solid #45475a;"
        "              border-radius:4px; padding:5px 10px; }"
        "QPushButton:hover { background:#45475a; }"
        "QComboBox  { background:#313244; color:#cdd6f4; border:1px solid #45475a;"
        "             padding:3px; }"
        "QSlider::groove:horizontal { background:#313244; height:4px; border-radius:2px; }"
        "QSlider::handle:horizontal { background:#89b4fa; width:12px; height:12px;"
        "                             margin:-4px 0; border-radius:6px; }"
        "QSpinBox, QDoubleSpinBox { background:#313244; color:#cdd6f4;"
        "                           border:1px solid #45475a; border-radius:3px; padding:2px; }"
    )

    _CRIMSON = "#C0392B"

    def __init__(self, visualizer, parent=None):
        super().__init__(parent)
        self.vis = visualizer

        self.setWindowTitle("Radial Density Profile")
        self.setMinimumSize(680, 540)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.setStyleSheet(self.DARK)

        # state
        self._atom_idx    = 0
        self._axis        = "Z"
        self._mode        = "D(r)"
        self._peak_thresh = 0.0002

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        self._fig = plt.Figure(figsize=(5.5, 4), dpi=100, facecolor="#1e1e2e")
        self._ax  = self._fig.add_axes([0.12, 0.13, 0.84, 0.76])
        self._canvas = FigureCanvas(self._fig)
        self._canvas.setMinimumHeight(320)
        self._nav = NavigationToolbar(self._canvas, self)
        self._nav.setStyleSheet(
            "QToolBar { background:#2a2a3e; border:1px solid #313244; }"
            "QToolButton { color:#cdd6f4; background:transparent; border-radius:3px; padding:2px; }"
            "QToolButton:hover { background:#45475a; }"
        )
        root.addWidget(self._nav)
        root.addWidget(self._canvas, stretch=1)

        # controls row 1
        c1 = QHBoxLayout(); c1.setSpacing(8)

        cg = QGroupBox("Cube")
        cl = QHBoxLayout(cg); cl.setContentsMargins(6, 4, 6, 4)
        self._cube_combo = QComboBox(); self._cube_combo.setMinimumWidth(160)
        self._populate_cube_combo()
        self._cube_combo.currentIndexChanged.connect(self._on_cube_changed)
        cl.addWidget(self._cube_combo)
        c1.addWidget(cg)

        ag = QGroupBox("Centre atom (1-based)")
        al = QHBoxLayout(ag); al.setContentsMargins(6, 4, 6, 4); al.setSpacing(4)
        self._atom_spin = QSpinBox()
        self._atom_spin.setMinimum(1)
        self._atom_spin.setMaximum(max(1, self._n_atoms()))
        self._atom_spin.setValue(self._atom_idx + 1)
        self._atom_spin.setFixedWidth(60)
        self._atom_spin.valueChanged.connect(lambda v: self._set("_atom_idx", v - 1))
        self._auto_btn = QPushButton("Heaviest")
        self._auto_btn.setFixedHeight(24)
        self._auto_btn.setToolTip("Select atom with highest atomic number")
        self._auto_btn.clicked.connect(self._pick_heaviest)
        al.addWidget(self._atom_spin); al.addWidget(self._auto_btn)
        c1.addWidget(ag)

        xg = QGroupBox("Axis")
        xl = QHBoxLayout(xg); xl.setContentsMargins(6, 4, 6, 4)
        self._axis_grp = QButtonGroup(self)
        for name in ("X", "Y", "Z"):
            rb = QRadioButton(name); rb.setChecked(name == self._axis)
            self._axis_grp.addButton(rb); xl.addWidget(rb)
        self._axis_grp.buttonClicked.connect(lambda b: self._set("_axis", b.text()))
        c1.addWidget(xg)

        mg = QGroupBox("Mode")
        ml = QHBoxLayout(mg); ml.setContentsMargins(6, 4, 6, 4)
        self._mode_grp = QButtonGroup(self)
        _mode_opts = [
            ("\u03c8\u00b2\u00b7r\u00b2", "D(r)"),
            ("\u03c8\u00b2(r)",            "psi2"),
            ("\u03c8(r)",                  "psi"),
        ]
        for lbl, key in _mode_opts:
            rb = QRadioButton(lbl); rb.setChecked(key == self._mode)
            rb.setProperty("mode_key", key)
            self._mode_grp.addButton(rb); ml.addWidget(rb)
        self._mode_grp.buttonClicked.connect(
            lambda b: self._set("_mode", b.property("mode_key")))
        c1.addWidget(mg, stretch=1)
        root.addLayout(c1)

        # controls row 2
        c2 = QHBoxLayout(); c2.setSpacing(8)

        og = QGroupBox("Options")
        ol = QHBoxLayout(og); ol.setContentsMargins(6, 4, 6, 4); ol.setSpacing(10)
        self._smooth_chk = QCheckBox("PCHIP smooth"); self._smooth_chk.setChecked(True)
        self._peaks_chk  = QCheckBox("Mark peaks");   self._peaks_chk.setChecked(True)
        self._smooth_chk.stateChanged.connect(lambda _: self._redraw())
        self._peaks_chk.stateChanged.connect(lambda _: self._redraw())
        ol.addWidget(self._smooth_chk); ol.addWidget(self._peaks_chk)
        c2.addWidget(og)

        tg = QGroupBox("Peak threshold")
        tl = QHBoxLayout(tg); tl.setContentsMargins(6, 4, 6, 4)
        self._thresh_spin = QDoubleSpinBox()
        self._thresh_spin.setRange(0.0, 1.0); self._thresh_spin.setDecimals(6)
        self._thresh_spin.setSingleStep(0.0001)
        self._thresh_spin.setValue(self._peak_thresh)
        self._thresh_spin.setFixedWidth(90)
        self._thresh_spin.valueChanged.connect(lambda v: self._set("_peak_thresh", v))
        tl.addWidget(self._thresh_spin)
        c2.addWidget(tg)

        c2.addStretch()
        for label, white in [("Save (dark)", False), ("Save (white)", True)]:
            b = QPushButton(label); b.setFixedHeight(30)
            b.clicked.connect(lambda _, w=white: self._save_figure(w))
            c2.addWidget(b)
        root.addLayout(c2)

        self._redraw()

    # ── helpers ───────────────────────────────────────────────────────────

    def _set(self, attr, value):
        setattr(self, attr, value)
        self._redraw()

    def _populate_cube_combo(self):
        self._cube_combo.blockSignals(True)
        prev = self._cube_combo.currentIndex()
        self._cube_combo.clear()
        for f in self.vis.cube_files:
            self._cube_combo.addItem(os.path.basename(f))
        self._cube_combo.setCurrentIndex(
            max(0, prev if 0 <= prev < self._cube_combo.count()
                else self.vis.current_cube_index))
        self._cube_combo.blockSignals(False)

    def _current_cube(self):
        idx = self._cube_combo.currentIndex()
        return self.vis.cubes[idx] if 0 <= idx < len(self.vis.cubes) else None

    def _n_atoms(self):
        cube = self._current_cube()
        return len(cube["atoms"]) if cube else 1

    def _on_cube_changed(self):
        n = self._n_atoms()
        self._atom_spin.setMaximum(max(1, n))
        self._atom_spin.setValue(min(self._atom_spin.value(), n))
        self._redraw()

    def _pick_heaviest(self):
        cube = self._current_cube()
        if cube is None:
            return
        idx = int(np.argmax(cube["atoms"]))
        self._atom_idx = idx
        self._atom_spin.blockSignals(True)
        self._atom_spin.setValue(idx + 1)
        self._atom_spin.blockSignals(False)
        self._redraw()

    # ── computation — mirrors standalone radial_density() ─────────────────

    def _compute(self, cube):
        """
        Sample psi along the chosen axis through the centre atom (positive
        half only), optionally PCHIP-smooth, then return (r_ang, profile)
        exactly as the standalone script does.
        """
        from scipy.interpolate import PchipInterpolator

        b2a  = 0.529177 if cube["unit_bohr"] else 1.0
        data = cube["data"]
        nx, ny, nz = cube["dimensions"]
        ox, oy, oz = cube["origin"]
        dx, dy, dz = cube["spacing"]

        atom_idx   = min(self._atom_idx, len(cube["coordinates"]) - 1)
        cx, cy, cz = cube["coordinates"][atom_idx]

        x_arr = ox + np.arange(nx) * dx
        y_arr = oy + np.arange(ny) * dy
        z_arr = oz + np.arange(nz) * dz

        ix = int(np.argmin(np.abs(x_arr - cx)))
        iy = int(np.argmin(np.abs(y_arr - cy)))
        iz = int(np.argmin(np.abs(z_arr - cz)))

        if self._axis == "Z":
            psi_1d   = data[ix, iy, :]
            r_native = z_arr - cz
        elif self._axis == "Y":
            psi_1d   = data[ix, :, iz]
            r_native = y_arr - cy
        else:
            psi_1d   = data[:, iy, iz]
            r_native = x_arr - cx

        r_ang = r_native * b2a
        pos   = r_ang > 0
        r_pos = r_ang[pos]
        p_pos = psi_1d[pos]

        if len(r_pos) < 3:
            return np.array([0.0, 1.0]), np.array([0.0, 0.0])

        if self._smooth_chk.isChecked():
            sort_i       = np.argsort(r_pos)
            r_pos, p_pos = r_pos[sort_i], p_pos[sort_i]
            spl          = PchipInterpolator(r_pos, p_pos)
            r_fine       = np.linspace(r_pos[0], r_pos[-1], 800)
            p_fine       = spl(r_fine)
        else:
            r_fine, p_fine = r_pos, p_pos

        if self._mode == "D(r)":
            profile = p_fine**2 * r_fine**2
        elif self._mode == "psi2":
            profile = p_fine**2
        else:
            profile = p_fine

        return r_fine, profile

    # ── drawing — mirrors plot_radial_density() ───────────────────────────

    def _redraw(self, *_):
        cube = self._current_cube()
        if cube is None:
            return
        try:
            r, D = self._compute(cube)
        except Exception:
            return

        from scipy.signal import find_peaks as _fp

        ax = self._ax
        ax.cla()

        self._fig.patch.set_facecolor("#1e1e2e")
        ax.set_facecolor("#1e1e2e")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_edgecolor("#45475a")
        ax.tick_params(colors="#a6adc8", direction="in",
                       which="both", length=5, width=1.0, labelsize=10)

        c = self._CRIMSON

        # Filled area + line -- exactly as in the script
        ax.fill_between(r, D, color=c, alpha=0.20, linewidth=0)
        ax.plot(r, D, color=c, linewidth=2.4, solid_capstyle="round")

        # Peak markers
        if self._peaks_chk.isChecked() and len(D) > 3:
            peaks, _ = _fp(D, height=self._peak_thresh)
            if len(peaks):
                ax.plot(r[peaks], D[peaks], marker="x", color=c,
                        markersize=9, markeredgewidth=2.2,
                        linestyle="none", zorder=10)

        # Annotation top-right in crimson italic
        cube_name = os.path.basename(
            self.vis.cube_files[self._cube_combo.currentIndex()])
        a_idx = min(self._atom_idx, len(cube["atoms"]) - 1)
        e     = ELEMENT_DATA.get(int(cube["atoms"][a_idx]))
        sym   = e[0] if e else "?"
        ax.text(0.97, 0.92,
                f"{cube_name}\natom {a_idx+1} ({sym}), {self._axis}-axis",
                transform=ax.transAxes, ha="right", va="top",
                color=c, fontsize=8, fontstyle="italic")

        # Axis labels with Unicode
        ax.set_xlabel("r  /  \u00c5", fontsize=11, labelpad=7, color="#cdd6f4")
        ylabel = {
            "D(r)": "\u03c8\u00b2 \u00b7 r\u00b2  (arb.)",
            "psi2": "\u03c8\u00b2(r)  (arb.)",
            "psi":  "\u03c8(r)  (arb.)",
        }[self._mode]
        ax.set_ylabel(ylabel, fontsize=11, labelpad=9, color="#cdd6f4")

        ax.set_xlim(0, max(4.0, float(r.max()) * 1.05))
        if self._mode != "psi":
            ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))
        ax.grid(True, color="#313244", linewidth=0.5, alpha=0.6)

        self._canvas.draw_idle()

    # ── save ─────────────────────────────────────────────────────────────

    def _apply_print_style(self):
        """Recolour the axes for a white print background."""
        self._fig.patch.set_facecolor("white")
        self._ax.set_facecolor("white")
        for key, spine in self._ax.spines.items():
            spine.set_visible(True)
            spine.set_edgecolor(
                "#333333" if key in ("bottom", "left") else "#cccccc")
        self._ax.tick_params(colors="black", labelsize=10)
        self._ax.xaxis.label.set_color("black")
        self._ax.yaxis.label.set_color("black")
        for lbl in (self._ax.get_xticklabels() + self._ax.get_yticklabels()):
            lbl.set_color("black")

    def _restore_dark_style(self, fig_fc, ax_fc, spine_state):
        """
        Undo _apply_print_style.  Each spine's original visibility is restored
        as well as its colour, since this plot hides only some of them.
        """
        self._fig.patch.set_facecolor(fig_fc)
        self._ax.set_facecolor(ax_fc)
        for key, (col, vis) in spine_state.items():
            self._ax.spines[key].set_edgecolor(col)
            self._ax.spines[key].set_visible(vis)
        self._ax.tick_params(colors="#a6adc8", labelsize=10)
        self._ax.xaxis.label.set_color("#cdd6f4")
        self._ax.yaxis.label.set_color("#cdd6f4")
        for lbl in (self._ax.get_xticklabels() + self._ax.get_yticklabels()):
            lbl.set_color("#a6adc8")

    def _save_figure(self, white_bg=False):
        path = _prompt_figure_save_path(
            self, "Save Radial Density Plot",
            "radial_white.png" if white_bg else "radial_dark.png")
        if path is None:
            return

        self._canvas.draw()

        if not white_bg:
            _save_figure_to_path(self, self._fig, path,
                                 self._fig.get_facecolor())
            return

        fig_fc = self._fig.get_facecolor()
        ax_fc = self._ax.get_facecolor()
        ax_sp = {k: (s.get_edgecolor(), s.get_visible())
                 for k, s in self._ax.spines.items()}
        try:
            self._apply_print_style()
            self._canvas.draw()
            _save_figure_to_path(self, self._fig, path, "white")
        finally:
            self._restore_dark_style(fig_fc, ax_fc, ax_sp)
            self._canvas.draw_idle()

    def showEvent(self, event):
        self._populate_cube_combo()
        self._atom_spin.setMaximum(max(1, self._n_atoms()))
        self._redraw()
        super().showEvent(event)


class SourceDetailsDialog(QDialog):
    """Display parsed basis functions and orbital coefficients in tables."""

    def __init__(self, details, parent=None):
        super().__init__(parent)
        self.details = details or {}
        self.setWindowTitle("Basis Set and Orbital Coefficients")
        self.resize(1180, 720)

        layout = QVBoxLayout(self)

        source_type = self.details.get("source_type", "Unknown")
        source_path = self.details.get("source_path", "")
        spin = str(self.details.get("spin", "alpha")).capitalize()
        orbitals = self.details.get("orbitals", [])
        basis_rows = self.details.get("basis_functions", [])

        summary = QLabel(
            f"<b>Source:</b> {source_type} &nbsp;&nbsp; "
            f"<b>Spin:</b> {spin} &nbsp;&nbsp; "
            f"<b>Basis functions:</b> {len(basis_rows)} &nbsp;&nbsp; "
            f"<b>Orbitals:</b> {len(orbitals)}<br>"
            f"<span style='color:#a6adc8'>{source_path}</span>"
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)

        tabs = QTabWidget()
        tabs.addTab(self._build_basis_table(basis_rows), "Basis Functions")
        tabs.addTab(self._build_coeff_table(basis_rows, orbitals), "Orbital Coefficients")
        if self.details.get("population_analysis"):
            tabs.addTab(
                self._build_population_tab(self.details["population_analysis"]),
                "Population Analysis"
            )
        layout.addWidget(tabs, stretch=1)

        btns = QDialogButtonBox(QDialogButtonBox.Close)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _make_table(self, rows, columns, *, numeric_cols=None,
                    stretch_cols=None, fixed_widths=None, monospace_cols=None):
        numeric_cols = set(numeric_cols or [])
        stretch_cols = set(stretch_cols or [])
        fixed_widths = fixed_widths or {}
        monospace_cols = set(monospace_cols or [])

        table = QTableWidget(len(rows), len(columns))
        table.setAlternatingRowColors(False)     # every row on the background colour
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        table.verticalHeader().setVisible(False)
        table.setHorizontalHeaderLabels([label for label, _ in columns])
        table.setWordWrap(False)

        for r, row in enumerate(rows):
            for c, (_, key) in enumerate(columns):
                value = row.get(key, "")
                if value is None:
                    value = ""
                elif key in numeric_cols:
                    value = f"{float(value): .6f}"
                item = QTableWidgetItem(str(value))
                if key in numeric_cols:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if key in monospace_cols:
                    item.setFont(QFont("Consolas", 9))
                table.setItem(r, c, item)

        header = table.horizontalHeader()
        for c, (_, key) in enumerate(columns):
            if key in stretch_cols:
                header.setSectionResizeMode(c, QHeaderView.Stretch)
            elif key in fixed_widths:
                header.setSectionResizeMode(c, QHeaderView.Fixed)
                table.setColumnWidth(c, fixed_widths[key])
            else:
                header.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        return table

    def _build_basis_table(self, basis_rows):
        max_nprim = max((int(row.get("n_prim", 0)) for row in basis_rows), default=0)
        columns = [
            ("N", "N"),
            ("Center", "CENTER"),
            ("Atom Z", "ATOM_Z"),
            ("Shell", "shell_num"),
            ("Orbital", "orb_val"),
            ("nPrim", "n_prim"),
        ]
        for i in range(max_nprim):
            columns.append((f"Exp{i+1}", f"exp_{i+1}"))
            columns.append((f"Coeff{i+1}", f"coeff_{i+1}"))

        expanded_rows = []
        for bf in basis_rows:
            row = dict(bf)
            exps = bf.get("exps", [])
            coeffs = bf.get("coeffs", [])
            for i in range(max_nprim):
                row[f"exp_{i+1}"] = exps[i] if i < len(exps) else None
                row[f"coeff_{i+1}"] = coeffs[i] if i < len(coeffs) else None
            expanded_rows.append(row)

        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._make_table(
            expanded_rows,
            columns,
            numeric_cols={
                *(f"exp_{i+1}" for i in range(max_nprim)),
                *(f"coeff_{i+1}" for i in range(max_nprim)),
            },
            fixed_widths={
                "N": 52,
                "CENTER": 68,
                "ATOM_Z": 68,
                "shell_num": 68,
                "orb_val": 82,
                "n_prim": 68,
                **{f"exp_{i+1}": 96 for i in range(max_nprim)},
                **{f"coeff_{i+1}": 96 for i in range(max_nprim)},
            },
            monospace_cols={
                *(f"exp_{i+1}" for i in range(max_nprim)),
                *(f"coeff_{i+1}" for i in range(max_nprim)),
            },
        ))
        return widget

    _FROZEN_COLS = [
        ("N",       "N",       52),
        ("Center",  "CENTER",  68),
        ("Orbital", "orb_val", 82),
    ]

    @staticmethod
    def _orbital_column_title(orbital):
        """Multi-line header for one orbital: label, then energy and occupation."""
        label = orbital.get("label", orbital.get("index", "?"))
        title = label if len(label) <= 18 else label[-18:]
        energy = orbital.get("energy")
        occupation = orbital.get("occupation")
        if energy is not None:
            title += f"\nE={energy:.4f}"
        if occupation is not None:
            title += f"\nocc={occupation:.3f}"
        return title

    def _coeff_row_data(self, basis_rows, orbitals):
        """
        Assemble the coefficient grid.

        Returns (rows, scroll_columns) where each row holds the three frozen
        fields plus one entry per orbital column, keyed by that column's key.
        """
        rows = [{
            "N":       bf.get("N", ""),
            "CENTER":  bf.get("CENTER", ""),
            "orb_val": bf.get("orb_val", ""),
        } for bf in basis_rows]

        scroll_columns = []
        for orbital in orbitals:
            title = self._orbital_column_title(orbital)
            key = (f"orb_{orbital.get('index', len(self._FROZEN_COLS) + len(scroll_columns))}")
            scroll_columns.append((title, key))
            for row, coeff in zip(rows, orbital.get("coefficients", [])):
                row[key] = coeff
        return rows, scroll_columns

    @staticmethod
    def _configure_coeff_table(table, labels, header_height, scrollbars):
        """
        Apply the settings both halves of the coefficient view share, and
        return the horizontal header for per-column setup.

        *scrollbars* is used for both directions: the frozen half turns them
        off and lets the scrollable half drive.
        """
        table.setAlternatingRowColors(False)     # every row on the background colour
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        table.verticalHeader().setVisible(False)
        table.setHorizontalHeaderLabels(labels)
        table.setWordWrap(False)
        table.setHorizontalScrollBarPolicy(scrollbars)
        table.setVerticalScrollBarPolicy(scrollbars)
        header = table.horizontalHeader()
        header.setFixedHeight(header_height)
        return header

    @staticmethod
    def _link_coeff_tables(frozen_table, scroll_table, n_rows):
        """
        Keep the frozen and scrollable halves showing the same rows: matching
        row heights, a shared vertical scroll position, and mirrored selection.
        """
        for r in range(n_rows):
            frozen_table.setRowHeight(r, scroll_table.rowHeight(r))
        scroll_table.verticalHeader().sectionResized.connect(
            lambda idx, _old, new: frozen_table.setRowHeight(idx, new))

        # scroll_table is the master for vertical position
        scroll_table.verticalScrollBar().valueChanged.connect(
            frozen_table.verticalScrollBar().setValue)
        frozen_table.verticalScrollBar().valueChanged.connect(
            scroll_table.verticalScrollBar().setValue)
        frozen_table.set_sync_peer(scroll_table)
        scroll_table.set_sync_peer(frozen_table)

        # A re-entrancy guard: mirroring a selection triggers the peer's own
        # itemSelectionChanged, which would otherwise bounce back.
        syncing = [False]

        def mirror(source, target):
            if syncing[0]:
                return
            syncing[0] = True
            rows = {idx.row() for idx in source.selectedIndexes()}
            target.clearSelection()
            for r in rows:
                target.selectRow(r)
            syncing[0] = False

        scroll_table.itemSelectionChanged.connect(
            lambda: mirror(scroll_table, frozen_table))
        frozen_table.itemSelectionChanged.connect(
            lambda: mirror(frozen_table, scroll_table))

    def _build_frozen_half(self, rows, header_height):
        """The fixed-width N / Center / Orbital columns."""
        table = _SyncedTableWidget(len(rows), len(self._FROZEN_COLS))
        header = self._configure_coeff_table(
            table, [lbl for lbl, _, _ in self._FROZEN_COLS],
            header_height, Qt.ScrollBarAlwaysOff)
        table.setFocusPolicy(Qt.NoFocus)
        table.set_freeze_horizontal(True)
        for c, (_, _, w) in enumerate(self._FROZEN_COLS):
            header.setSectionResizeMode(c, QHeaderView.Fixed)
            table.setColumnWidth(c, w)
        table.setFixedWidth(
            sum(w for _, _, w in self._FROZEN_COLS) + 2)   # +2 for border

        for r, row in enumerate(rows):
            for c, (_, key, _) in enumerate(self._FROZEN_COLS):
                table.setItem(r, c, QTableWidgetItem(str(row.get(key, ""))))
        return table

    def _build_scroll_half(self, rows, scroll_columns, header_height):
        """The scrollable per-orbital coefficient columns."""
        table = _SyncedTableWidget(len(rows), len(scroll_columns))
        header = self._configure_coeff_table(
            table, [lbl for lbl, _ in scroll_columns],
            header_height, Qt.ScrollBarAsNeeded)
        for c in range(len(scroll_columns)):
            header.setSectionResizeMode(c, QHeaderView.Fixed)
            table.setColumnWidth(c, 112)

        mono_font = QFont("Consolas", 9)
        for r, row in enumerate(rows):
            for c, (_, key) in enumerate(scroll_columns):
                val = row.get(key, "")
                text = "" if val == "" or val is None else f"{float(val): .6f}"
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                item.setFont(mono_font)
                table.setItem(r, c, item)
        return table

    def _build_coeff_table(self, basis_rows, orbitals):
        rows, scroll_columns = self._coeff_row_data(basis_rows, orbitals)

        # The scroll columns carry multi-line headers (label + E= + occ=), so
        # both halves get a fixed height derived from the tallest one --
        # roughly 18px per line plus 8px padding -- to keep them aligned.
        max_header_lines = max(
            (title.count('\n') + 1 for title, _ in scroll_columns), default=1)
        header_height = max_header_lines * 18 + 8

        frozen_table = self._build_frozen_half(rows, header_height)
        scroll_table = self._build_scroll_half(rows, scroll_columns, header_height)
        self._link_coeff_tables(frozen_table, scroll_table, len(rows))

        container = QWidget()
        h_layout = QHBoxLayout(container)
        h_layout.setContentsMargins(0, 0, 0, 0)
        h_layout.setSpacing(0)
        h_layout.addWidget(frozen_table)
        h_layout.addWidget(scroll_table, stretch=1)
        return container

    def _build_population_tab(self, population):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        report = QPlainTextEdit()
        report.setReadOnly(True)
        report.setLineWrapMode(QPlainTextEdit.NoWrap)
        report.setPlainText(_population_report_text(population))
        report.setFont(QFont("Consolas", 10))
        layout.addWidget(report, stretch=1)
        return widget
