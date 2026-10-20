"""
Dark and light interface themes.

Every widget in the app is styled with dark colours, written straight into
its stylesheet. The light theme is those same stylesheets with each dark
colour swapped for its light counterpart (DARK_TO_LIGHT), so no widget needs
to know which theme is on.

ThemeManager applies the swap to every widget, and while the light theme is
on it also catches each stylesheet set later (a dialog opened afterwards, a
colour swatch updated) and swaps that too. Switching back to dark restores
the original stylesheets. List and table items with a dark-theme text colour
(the green "unsaved" marker, for instance) are swapped as well, and so is the
colour of rich-text spans in labels.

The 3D background and the colours inside plots are content, not interface,
and are left alone.
"""
import re

from PyQt5.QtCore import QEvent, QObject, Qt
from PyQt5.QtGui import QBrush, QColor
from PyQt5.QtWidgets import QLabel, QListWidget, QTableWidget, QWidget

DARK, LIGHT = "dark", "light"

# Dark colour -> light counterpart. The first group is the main palette, the
# second the slate palette of the orbital picker dialogs.
DARK_TO_LIGHT = {
    "#1e1e2e": "#eff1f5",   # window background; text on accent
    "#2a2a3e": "#e6e9ef",   # panels
    "#181825": "#dce0e8",   # lists, frames
    "#313244": "#ccd0da",   # borders, buttons
    "#45475a": "#bcc0cc",   # borders, hover
    "#6c7086": "#9ca0b0",
    "#9399b2": "#7c7f93",
    "#a6adc8": "#6c6f85",   # muted text
    "#cdd6f4": "#4c4f69",   # text
    "#89b4fa": "#1e66f5",   # accent
    "#a6e3a1": "#40a02b",   # green
    "#f38ba8": "#d20f39",   # red
    "#fab387": "#fe640b",   # orange
    "#f9e2af": "#df8e1d",   # yellow

    "#0f1117": "#f8fafc",
    "#1a2332": "#f1f5f9",
    "#1e2937": "#e2e8f0",
    "#334155": "#cbd5e1",
    "#475569": "#94a3b8",
    "#60a5fa": "#2563eb",
    "#7dd3fc": "#0369a1",
    "#e0e0e0": "#1e293b",
}
LIGHT_TO_DARK = {light: dark for dark, light in DARK_TO_LIGHT.items()}

# The interface stylesheet for widgets that have none of their own (message
# boxes, file dialogs, plain dialogs), in dark colours.
BASE_STYLE = """
QMainWindow, QDialog { background:#1e1e2e; color:#cdd6f4; }
QWidget { color:#cdd6f4; }
QScrollArea, QScrollArea > QWidget > QWidget { background:transparent; }
QToolBar { background:#1e1e2e; border-bottom:2px solid #313244; }
QStatusBar { color:#a6adc8; }
QPushButton, QToolButton { background:#2a2a3e; color:#cdd6f4; border:1px solid #45475a;
                           border-radius:4px; padding:4px 6px; }
QPushButton:hover, QToolButton:hover { background:#45475a; }
QPushButton:checked, QToolButton:checked { background:#89b4fa; color:#1e1e2e; font-weight:bold; }
QPushButton:disabled, QToolButton:disabled { color:#6c7086; }
QComboBox { background:#2a2a3e; color:#cdd6f4; border:1px solid #45475a; padding:3px; }
QSlider::groove:horizontal { background:#313244; height:4px; border-radius:2px; }
QSlider::handle:horizontal { background:#89b4fa; width:12px; height:12px;
                             margin:-4px 0; border-radius:6px; }
QAbstractItemView { background:#181825; color:#cdd6f4; border:1px solid #313244;
                    selection-background-color:#89b4fa; selection-color:#1e1e2e; }
QListWidget::item:selected { background:#89b4fa; color:#1e1e2e; }
QHeaderView::section { background:#313244; color:#cdd6f4; border:none;
                       border-right:1px solid #45475a; padding:3px 6px; }
QTableCornerButton::section { background:#313244; border:none; }
QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit {
    background:#2a2a3e; color:#cdd6f4; border:1px solid #45475a;
    border-radius:3px; padding:2px; }
QGroupBox { color:#89b4fa; border:1px solid #313244; border-radius:4px;
            margin-top:6px; padding-top:8px; }
QGroupBox::title { subcontrol-origin:margin; left:8px; color:#89b4fa; }
QTabWidget::pane { border:1px solid #313244; }
QTabBar::tab { background:#2a2a3e; color:#cdd6f4; border:1px solid #313244;
               padding:4px 12px; }
QTabBar::tab:selected { background:#89b4fa; color:#1e1e2e; }
QMenu { background:#2a2a3e; color:#cdd6f4; border:1px solid #45475a; }
QMenu::item:selected { background:#89b4fa; color:#1e1e2e; }
QToolTip { background:#313244; color:#cdd6f4; border:1px solid #45475a; }
QProgressBar { background:#181825; color:#cdd6f4; border:1px solid #45475a;
               border-radius:3px; text-align:center; }
QProgressBar::chunk { background:#89b4fa; }
"""

_HEX = re.compile(r"#[0-9a-fA-F]{6}\b")
_ORIGINAL = "_ui_theme_dark_style"     # widget property: the stylesheet before the swap
_SWAPPED = "_ui_theme_light_style"     # widget property: the stylesheet after it
_ORIGINAL_TEXT = "_ui_theme_dark_text"
_SWAPPED_TEXT = "_ui_theme_light_text"


def recolor(text, theme):
    """*text* (a stylesheet or rich text) with its colours for *theme*."""
    table = DARK_TO_LIGHT if theme == LIGHT else LIGHT_TO_DARK
    return _HEX.sub(lambda m: table.get(m.group(0).lower(), m.group(0)), text)


def base_style(theme):
    return recolor(BASE_STYLE, theme)


def color(dark_hex, theme):
    """A dark-palette colour as it appears in *theme*, e.g. for an item's text."""
    return recolor(dark_hex, theme)


class ThemeManager(QObject):
    """Applies a theme to the whole application. One per QApplication."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.theme = DARK
        app.setStyleSheet(base_style(DARK))

    def set_theme(self, theme):
        if theme == self.theme:
            return
        self.theme = theme
        # Only the light theme rewrites stylesheets as they are set, so the
        # dark theme (the default) costs nothing per event.
        if theme == LIGHT:
            self.app.installEventFilter(self)
        else:
            self.app.removeEventFilter(self)
        self.app.setStyleSheet(base_style(theme))
        for widget in self.app.allWidgets():
            self.restyle(widget)

    def color(self, dark_hex):
        return color(dark_hex, self.theme)

    def restyle(self, widget):
        """Give *widget* the current theme's colours."""
        if self.theme == LIGHT:
            self._swap_style(widget)
            if isinstance(widget, QLabel):
                self._swap_text(widget)
        else:
            self._restore_style(widget)
            if isinstance(widget, QLabel):
                self._restore_text(widget)
        if isinstance(widget, (QListWidget, QTableWidget)):
            self._recolor_items(widget)

    def eventFilter(self, obj, event):
        if (event.type() in (QEvent.StyleChange, QEvent.Polish)
                and isinstance(obj, QWidget) and self.theme == LIGHT):
            self.restyle(obj)
        return False

    # Stylesheets ------------------------------------------------------------

    @staticmethod
    def _swap_style(widget):
        sheet = widget.styleSheet()
        if not sheet:
            return
        light = recolor(sheet, LIGHT)
        if light == sheet:
            return
        widget.setProperty(_ORIGINAL, sheet)
        widget.setProperty(_SWAPPED, light)
        widget.setStyleSheet(light)

    @staticmethod
    def _restore_style(widget):
        original = widget.property(_ORIGINAL)
        if original is None:
            return
        # A stylesheet the app set after the swap is newer than the original.
        if widget.styleSheet() == widget.property(_SWAPPED):
            widget.setStyleSheet(original)
        widget.setProperty(_ORIGINAL, None)
        widget.setProperty(_SWAPPED, None)

    # Rich-text labels -------------------------------------------------------

    @staticmethod
    def _swap_text(label):
        text = label.text()
        if "<" not in text:
            return
        light = recolor(text, LIGHT)
        if light == text:
            return
        label.setProperty(_ORIGINAL_TEXT, text)
        label.setProperty(_SWAPPED_TEXT, light)
        label.setText(light)

    @staticmethod
    def _restore_text(label):
        original = label.property(_ORIGINAL_TEXT)
        if original is None:
            return
        if label.text() == label.property(_SWAPPED_TEXT):
            label.setText(original)
        label.setProperty(_ORIGINAL_TEXT, None)
        label.setProperty(_SWAPPED_TEXT, None)

    # Item text colours ------------------------------------------------------

    def _recolor_items(self, view):
        if isinstance(view, QListWidget):
            items = (view.item(r) for r in range(view.count()))
        else:
            items = (view.item(r, c) for r in range(view.rowCount())
                     for c in range(view.columnCount()))
        for item in items:
            if item is None:
                continue
            brush = item.data(Qt.ForegroundRole)
            if brush is None:
                continue
            old = QBrush(brush).color().name()
            new = self.color(old) if self.theme == LIGHT else recolor(old, DARK)
            if new != old:
                item.setForeground(QBrush(QColor(new)))
