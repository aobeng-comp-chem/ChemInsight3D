"""Bond-index window: Mayer, Wiberg and Nalewajski-Mrozek indices of the cube's source.

The basis is chosen at the top: the AO basis (default) and NAOs built from
the density for every source, and for NBO sources the atom-centred NBO
bases found next to the file (NAO, NHO, PNAO, PNHO). Every basis offers all
three methods. Each
basis is computed once in a worker thread (bond_orders.py) and kept by the
viewer, so switching back, or changing method or threshold, is instant.
"Label bonds in 3D view" hands the shown matrix to the viewer, which writes
the index next to every drawn bond, or only next to the bonds ticked in the
table's 3D column ("Checked bonds"), which keeps large systems readable.
"""
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
                             QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget,
                             QTableWidgetItem, QTabWidget, QVBoxLayout)

from analysis import bond_orders as bond_orders

BASIS_NOTES = {
    "AO": "AO basis: Mayer indices from the AO overlap.",
    bond_orders.COMPUTED_NAO_LABEL:
        "NAOs built from this file's density (Reed–Weinstock–Weinhold procedure); "
        "for the same density they are the NAOs NBO writes (.33).",
}


class BondOrderThread(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, path, basis_path=None, parent=None):
        super().__init__(parent)
        self.path = path
        self.basis_path = basis_path

    def run(self):
        try:
            self.finished.emit(bond_orders.compute_bond_orders(self.path, basis_path=self.basis_path))
        except Exception as e:
            self.error.emit(f"{type(e).__name__}: {e}")


def _item(text, align=Qt.AlignLeft):
    it = QTableWidgetItem(text)
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    it.setTextAlignment(align | Qt.AlignVCenter)
    return it


class BondOrderDialog(QDialog):
    """
    symbols     : element symbol per atom, in source order
    bases       : [(label, basis_path or None for AO), ...]
    on_basis    : callable(basis_path) -- asks the viewer for that basis'
                  result, which comes back through set_result()
    on_overlay  : callable(matrix or None, method, pairs) -- 3D labels on/off or
                  changed; pairs is None for every drawn bond, else the checked
                  [(i, j), ...] (0-based atoms)
    overlay_on  : whether the viewer is labelling bonds right now
    checked     : 0-based atom pairs ticked for labelling
    label_checked_only : start with "Checked bonds" chosen
    """

    LABEL_COL = 0

    def __init__(self, symbols, source_name, bases=(("AO", None),), on_basis=None,
                 on_overlay=None, method="mayer", threshold=bond_orders.DEFAULT_THRESHOLD,
                 overlay_on=False, checked=(), label_checked_only=False, parent=None):
        super().__init__(parent)
        self.result = None
        self.symbols = symbols
        self.on_basis = on_basis
        self.on_overlay = on_overlay
        self.checked = set(checked)
        self._wanted_method = method
        self.setWindowTitle(f"Bond Indices — {source_name}")
        self.resize(480, 580)

        lay = QVBoxLayout(self)
        basis_row = QHBoxLayout()
        basis_row.addWidget(QLabel("Basis:"))
        self.basis_combo = QComboBox()
        for label, value in bases:
            self.basis_combo.addItem(label, value)
        self.basis_combo.setEnabled(len(bases) > 1)
        self.basis_combo.setToolTip("AO and computed NAOs for any source; NBO sources also "
                                    "offer their atom-centred NBO bases (NAO, NHO, ...)")
        basis_row.addWidget(self.basis_combo, 1)
        lay.addLayout(basis_row)

        top = QHBoxLayout()
        top.addWidget(QLabel("Method:"))
        self.method_combo = QComboBox()
        top.addWidget(self.method_combo)
        top.addSpacing(12)
        top.addWidget(QLabel("Show ≥"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 5.0)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setValue(threshold)
        top.addWidget(self.threshold_spin)
        top.addStretch()
        lay.addLayout(top)

        tabs = QTabWidget()
        self.bond_table = QTableWidget(0, 4)
        self.bond_table.setHorizontalHeaderLabels(["3D", "Atom A", "Atom B", "Bond index"])
        self.bond_table.horizontalHeaderItem(self.LABEL_COL).setToolTip(
            "Tick the bonds to label in the 3D view (with \"Checked bonds\")")
        self.total_table = QTableWidget(0, 2)
        self.total_table.setHorizontalHeaderLabels(["Atom", "Total (valence)"])
        for t in (self.bond_table, self.total_table):
            t.verticalHeader().setVisible(False)
            t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            t.setSortingEnabled(True)
        self.bond_table.horizontalHeader().setSectionResizeMode(
            self.LABEL_COL, QHeaderView.ResizeToContents)
        tabs.addTab(self.bond_table, "Bonds")
        tabs.addTab(self.total_table, "Atom totals")
        lay.addWidget(tabs)

        self.note_label = QLabel("")
        self.note_label.setWordWrap(True)
        self.note_label.setStyleSheet("font-size:8pt;")
        lay.addWidget(self.note_label)

        bottom = QHBoxLayout()
        self.overlay_check = QCheckBox("Label bonds in 3D view")
        self.overlay_check.setChecked(overlay_on)
        self.overlay_check.setEnabled(on_overlay is not None)
        bottom.addWidget(self.overlay_check)
        self.label_combo = QComboBox()
        self.label_combo.addItem("All drawn bonds", False)
        self.label_combo.addItem("Checked bonds", True)
        self.label_combo.setCurrentIndex(1 if label_checked_only else 0)
        self.label_combo.setToolTip("Which bonds get a label: every bond drawn, or only "
                                    "those ticked in the 3D column of the Bonds table")
        bottom.addWidget(self.label_combo)
        bottom.addStretch()
        self.copy_btn = QPushButton("Copy as Text")
        close_btn = QPushButton("Close")
        bottom.addWidget(self.copy_btn)
        bottom.addWidget(close_btn)
        lay.addLayout(bottom)

        self.basis_combo.currentIndexChanged.connect(self._basis_changed)
        self.method_combo.currentIndexChanged.connect(self._refresh)
        self.threshold_spin.valueChanged.connect(self._refresh)
        self.overlay_check.toggled.connect(self._push_overlay)
        self.label_combo.currentIndexChanged.connect(self._labels_changed)
        self.bond_table.itemChanged.connect(self._check_changed)
        self.copy_btn.clicked.connect(self._copy)
        close_btn.clicked.connect(self.close)
        self.set_busy()

    # ── state from the viewer ────────────────────────────────────────────────

    @property
    def basis(self):
        return self.basis_combo.currentData()

    @property
    def method(self):
        return self.method_combo.currentData()

    def set_busy(self, text="Computing bond indices…"):
        self.result = None
        self._fill_tables(None)
        self.method_combo.setEnabled(False)
        self.copy_btn.setEnabled(False)
        self.note_label.setText(text)

    def set_error(self, text):
        self.set_busy(f"Bond indices could not be computed in this basis:\n{text}")
        if self.overlay_check.isChecked() and self.on_overlay is not None:
            self.on_overlay(None, None, None)

    def set_result(self, result):
        """Show a compute_bond_orders result (for the basis now selected)."""
        self.result = result
        wanted = self.method or self._wanted_method
        self.method_combo.blockSignals(True)
        self.method_combo.clear()
        for m in bond_orders.METHODS:
            if m in result["matrices"]:
                self.method_combo.addItem(bond_orders.METHOD_LABELS[m], m)
        self.method_combo.setCurrentIndex(max(0, self.method_combo.findData(wanted)))
        self.method_combo.blockSignals(False)
        self.method_combo.setEnabled(True)
        self.copy_btn.setEnabled(True)
        notes = [BASIS_NOTES.get(result["basis"], f"{result['basis']} basis.")]
        notes += result.get("notes", [])
        self.note_label.setText("\n".join(notes))
        self._refresh()

    def matrix(self):
        if self.result is None or self.method is None:
            return None
        return self.result["matrices"][self.method]

    @property
    def label_checked_only(self):
        return bool(self.label_combo.currentData())

    def label_pairs(self):
        """None to label every drawn bond, else the checked pairs listed in the table (0-based)."""
        if not self.label_checked_only:
            return None
        t = self.bond_table
        pairs = (t.item(r, self.LABEL_COL).data(Qt.UserRole) for r in range(t.rowCount()))
        return [p for p in pairs if p in self.checked]

    # ── display ──────────────────────────────────────────────────────────────

    def _basis_changed(self, _index):
        self._wanted_method = self.method or self._wanted_method
        self.set_busy()
        if self.on_basis is not None:
            self.on_basis(self.basis)

    def _atom_name(self, k):
        return f"{self.symbols[k - 1]}{k}"

    def _fill_tables(self, m):
        bonds = [] if m is None else bond_orders.bond_list(m, self.threshold_spin.value())
        t = self.bond_table
        t.blockSignals(True)                         # no _check_changed while filling
        t.setSortingEnabled(False)
        t.setRowCount(len(bonds))
        for r, (i, j, order) in enumerate(bonds):
            pair = (i - 1, j - 1)
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            check.setCheckState(Qt.Checked if pair in self.checked else Qt.Unchecked)
            check.setData(Qt.UserRole, pair)
            t.setItem(r, self.LABEL_COL, check)
            t.setItem(r, 1, _item(self._atom_name(i)))
            t.setItem(r, 2, _item(self._atom_name(j)))
            val = _item(f"{order:.4f}", Qt.AlignRight)
            val.setData(Qt.UserRole, order)
            t.setItem(r, 3, val)
        t.setSortingEnabled(True)
        t.blockSignals(False)

        t = self.total_table
        t.setSortingEnabled(False)
        t.setRowCount(0 if m is None else m.shape[0])
        for a in range(0 if m is None else m.shape[0]):
            t.setItem(a, 0, _item(self._atom_name(a + 1)))
            t.setItem(a, 1, _item(f"{m[a, a]:.4f}", Qt.AlignRight))
        t.setSortingEnabled(True)

    def _refresh(self):
        m = self.matrix()
        self._fill_tables(m)
        if m is not None and self.overlay_check.isChecked():
            self._push_overlay(True)

    def _check_changed(self, item):
        if item.column() != self.LABEL_COL:
            return
        pair = item.data(Qt.UserRole)
        if item.checkState() == Qt.Checked:
            self.checked.add(pair)
            if not self.label_checked_only:
                self.label_combo.setCurrentIndex(1)  # pushes the overlay itself
                return
        else:
            self.checked.discard(pair)
        if self.label_checked_only:
            self._labels_changed()

    def _labels_changed(self, _index=None):
        if self.overlay_check.isChecked():
            self._push_overlay(True)

    def _push_overlay(self, on):
        if self.on_overlay is None:
            return
        m = self.matrix()
        on = on and m is not None
        self.on_overlay(m if on else None, self.method, self.label_pairs() if on else None)

    def report_text(self):
        m = self.matrix()
        if m is None:
            return ""
        return bond_orders.bond_order_report(
            m, self.symbols, self.method, self.threshold_spin.value(), self.result["basis"])

    def _copy(self):
        QApplication.clipboard().setText(self.report_text())
