"""Orbital energy-level diagram and density of states, linked to an orbital picker.

The window draws one column of levels per spin (alpha, and beta for an open
shell) next to a Gaussian-broadened density of states on the same energy
axis. Clicking a level ticks or unticks that orbital in the picker, and
ticked orbitals are highlighted, so the diagram is another way to choose
which orbitals to compute.
"""
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QHBoxLayout,
                             QLabel, QSpinBox, QVBoxLayout)

from analysis import energy_levels as el

BG = "#1e1e2e"
PANEL = "#181825"
TEXT = "#cdd6f4"
MUTED = "#6c7086"
OCCUPIED = "#a6e3a1"
VIRTUAL = "#9399b2"
SELECTED = "#f9e2af"
FRONTIER = "#89b4fa"

COLUMN_WIDTH = 1.0
COLUMN_STEP = 2.1          # room for the HOMO/LUMO labels between columns

DARK = (
    "QDialog  { background:#1e1e2e; color:#cdd6f4; }"
    "QLabel   { color:#cdd6f4; }"
    "QCheckBox{ color:#cdd6f4; }"
    "QComboBox, QSpinBox, QDoubleSpinBox { background:#313244; color:#cdd6f4;"
    "           border:1px solid #45475a; border-radius:3px; padding:2px; }"
)


class EnergyDiagramDialog(QDialog):
    """
    spins       : [(name, energies_Ha, occupations), ...], one or two entries
    on_toggle   : callable(spin_index, orbital_index_0based), or None
    is_selected : callable(spin_index, orbital_index_0based) -> bool, or None
    """

    def __init__(self, spins, unit="Ha", on_toggle=None, is_selected=None,
                 title="Orbital Energies", parent=None):
        super().__init__(parent)
        self.spins = [(name, np.asarray(e, dtype=float), np.asarray(o, dtype=float))
                      for name, e, o in spins if e is not None and len(e)]
        self.on_toggle = on_toggle
        self.is_selected = is_selected or (lambda s, i: False)
        self.unit = unit if unit in el.HARTREE_TO else "Ha"
        self._collections = []                   # (LineCollection, spin index)
        self._fwhm_ha = 0.5 / el.HARTREE_TO["eV"]

        self.setWindowTitle(title)
        self.setMinimumSize(760, 600)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.setStyleSheet(DARK)

        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Unit:"))
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(list(el.HARTREE_TO))
        self.unit_combo.setCurrentText(self.unit)
        controls.addWidget(self.unit_combo)
        controls.addSpacing(10)
        controls.addWidget(QLabel("Levels below HOMO:"))
        self.below_spin = QSpinBox()
        self.below_spin.setRange(1, 500)
        self.below_spin.setValue(10)
        controls.addWidget(self.below_spin)
        controls.addWidget(QLabel("above LUMO:"))
        self.above_spin = QSpinBox()
        self.above_spin.setRange(1, 500)
        self.above_spin.setValue(10)
        controls.addWidget(self.above_spin)
        controls.addSpacing(10)
        self.dos_check = QCheckBox("DOS, FWHM")
        self.dos_check.setChecked(True)
        controls.addWidget(self.dos_check)
        self.fwhm_spin = QDoubleSpinBox()
        self.fwhm_spin.setDecimals(4)
        controls.addWidget(self.fwhm_spin)
        controls.addStretch()
        root.addLayout(controls)

        self.figure = Figure(figsize=(7, 6), dpi=100, facecolor=BG)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setStyleSheet(
            "QToolBar { background:#2a2a3e; border:1px solid #313244; }"
            "QToolButton { color:#cdd6f4; background:transparent; border-radius:3px; padding:2px; }"
            "QToolButton:hover { background:#45475a; }")
        root.addWidget(self.toolbar)
        root.addWidget(self.canvas, stretch=1)

        self.info_label = QLabel("Click a level to select or deselect that orbital.")
        self.info_label.setStyleSheet(f"color:{MUTED}; font-size:9pt;")
        root.addWidget(self.info_label)

        self._sync_fwhm_spin()
        self.unit_combo.currentTextChanged.connect(self._on_unit_changed)
        for w in (self.below_spin, self.above_spin):
            w.valueChanged.connect(self.redraw)
        self.dos_check.toggled.connect(self.redraw)
        self.fwhm_spin.valueChanged.connect(self._on_fwhm_changed)
        self.canvas.mpl_connect("pick_event", self._on_pick)
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(30)
        self._redraw_timer.timeout.connect(self.redraw)
        self.redraw()

    def schedule_redraw(self, *_args):
        """Redraw once after a burst of changes (e.g. Select All ticking every box)."""
        self._redraw_timer.start()

    # ── units ────────────────────────────────────────────────────────────────

    @property
    def factor(self):
        return el.HARTREE_TO[self.unit]

    def _sync_fwhm_spin(self):
        f = self.factor
        self.fwhm_spin.blockSignals(True)
        self.fwhm_spin.setRange(0.0001 * f, 1.0 * f)
        self.fwhm_spin.setSingleStep(0.005 * f)
        self.fwhm_spin.setSuffix(f" {self.unit}")
        self.fwhm_spin.setValue(self._fwhm_ha * f)
        self.fwhm_spin.blockSignals(False)

    def _on_unit_changed(self, unit):
        self.unit = unit
        self._sync_fwhm_spin()
        self.redraw()

    def _on_fwhm_changed(self, value):
        self._fwhm_ha = value / self.factor
        self.redraw()

    # ── drawing ──────────────────────────────────────────────────────────────

    def _energy_window(self):
        lows, highs = [], []
        for _name, e, o in self.spins:
            lo, hi = el.window(e, o, self.below_spin.value(), self.above_spin.value())
            lows.append(lo)
            highs.append(hi)
        return min(lows) * self.factor, max(highs) * self.factor

    def redraw(self):
        fig = self.figure
        fig.clear()
        show_dos = self.dos_check.isChecked()
        if show_dos:
            ax = fig.add_axes([0.10, 0.08, 0.50, 0.86])
            ax_dos = fig.add_axes([0.64, 0.08, 0.32, 0.86], sharey=ax)
        else:
            ax = fig.add_axes([0.12, 0.08, 0.84, 0.86])
            ax_dos = None
        for a in (ax, ax_dos):
            if a is None:
                continue
            a.set_facecolor(PANEL)
            a.tick_params(colors=TEXT, labelsize=8)
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
            for side in ("bottom", "left"):
                a.spines[side].set_edgecolor("#45475a")

        self._collections = []
        lo, hi = self._energy_window()
        for s, (name, e, o) in enumerate(self.spins):
            self._draw_column(ax, s, name, e * self.factor, o)
        ax.set_xlim(-COLUMN_WIDTH / 2 - 0.45,
                    COLUMN_STEP * (len(self.spins) - 1) + COLUMN_WIDTH / 2 + 0.9)
        ax.set_xticks([COLUMN_STEP * s for s in range(len(self.spins))])
        ax.set_xticklabels([name for name, _e, _o in self.spins], color=TEXT)
        ax.set_ylim(lo, hi)
        ax.set_ylabel(f"Energy ({self.unit})", color=TEXT)

        if ax_dos is not None:
            self._draw_dos(ax_dos, lo, hi)
        self.canvas.draw_idle()

    def _draw_column(self, ax, s, name, energies, occupations):
        x0 = COLUMN_STEP * s
        pos = el.level_positions(energies, tol=el.DEGENERACY_TOL * self.factor,
                                 width=COLUMN_WIDTH) + x0
        segments = [[(a, y), (b, y)] for (a, b), y in zip(pos, energies)]
        occupied = occupations[:len(energies)] > el.OCCUPIED_THRESHOLD
        selected = np.array([self.is_selected(s, i) for i in range(len(energies))], dtype=bool)
        colors = np.where(selected, SELECTED, np.where(occupied, OCCUPIED, VIRTUAL))
        widths = np.where(selected, 3.0, 1.6)
        lc = LineCollection(segments, colors=list(colors), linewidths=widths, picker=4)
        ax.add_collection(lc)
        self._collections.append((lc, s))

        homo, lumo = el.frontier(energies, occupations)
        for idx, tag in ((homo, "HOMO"), (lumo, "LUMO")):
            if idx is not None:
                # At the column edge, clear of any degenerate partner's line.
                ax.text(x0 + COLUMN_WIDTH / 2 + 0.05, energies[idx], f"{tag} ({idx + 1})",
                        color=FRONTIER, fontsize=8, va="center")
        if homo is not None and lumo is not None:
            xg = x0 - COLUMN_WIDTH / 2 - 0.12
            ax.annotate("", xy=(xg, energies[lumo]), xytext=(xg, energies[homo]),
                        arrowprops=dict(arrowstyle="<->", color=FRONTIER, lw=1))
            ax.text(xg - 0.04, 0.5 * (energies[homo] + energies[lumo]),
                    f"{energies[lumo] - energies[homo]:.3f}", color=FRONTIER, fontsize=8,
                    rotation=90, ha="right", va="center")

    def _draw_dos(self, ax, lo, hi):
        grid = np.linspace(lo, hi, 600)
        fwhm = self._fwhm_ha * self.factor
        sign = (1.0, -1.0)
        colors = ("#89b4fa", "#f38ba8")
        top = 0.0
        for s, (name, e, o) in enumerate(self.spins):
            e = e * self.factor
            occupied = o[:len(e)] > el.OCCUPIED_THRESHOLD
            total = el.density_of_states(e, grid, fwhm)
            filled = el.density_of_states(e[occupied], grid, fwhm) if occupied.any() else 0 * grid
            sg = sign[s] if len(self.spins) > 1 else 1.0
            ax.plot(sg * total, grid, color=colors[s], lw=1.2, label=name)
            ax.fill_betweenx(grid, 0, sg * filled, color=colors[s], alpha=0.25)
            top = max(top, float(total.max()))
        ax.axvline(0, color="#45475a", lw=0.8)
        ax.set_xlim(-1.05 * top if len(self.spins) > 1 else 0, 1.05 * top or 1)
        ax.set_xlabel(f"DOS (states / {self.unit})", color=TEXT)
        ax.tick_params(labelleft=False)
        if len(self.spins) > 1:
            leg = ax.legend(fontsize=8, loc="upper right", frameon=True)
            leg.get_frame().set_facecolor(PANEL)
            for t in leg.get_texts():
                t.set_color(TEXT)

    # ── interaction ──────────────────────────────────────────────────────────

    def level_text(self, s, i):
        name, e, o = self.spins[s]
        return (f"{name} orbital {i + 1}: {e[i] * self.factor:.4f} {self.unit}, "
                f"occupation {o[i]:.3f}")

    def toggle(self, s, i):
        """Tick or untick orbital i of spin s in the picker, then redraw."""
        if self.on_toggle is not None:
            self.on_toggle(s, i)
        state = "selected" if self.is_selected(s, i) else "deselected"
        self.info_label.setText(f"{self.level_text(s, i)} — {state}")
        self.redraw()

    def _on_pick(self, event):
        for lc, s in self._collections:
            if event.artist is lc and len(event.ind):
                # Overlapping hits: take the level nearest the click.
                e = self.spins[s][1] * self.factor
                y = event.mouseevent.ydata
                i = min(event.ind, key=lambda k: abs(e[k] - y)) if y is not None else event.ind[0]
                self.toggle(s, int(i))
                return
