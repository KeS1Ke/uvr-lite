"""Keyboard-accessible empty queue with a scalable waveform."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QPushButton, QSizePolicy

from .theme import TOKENS

_BARS = (3, 5, 9, 6, 12, 23, 15, 9, 19, 38, 27, 12, 18, 32, 52, 37, 19, 10,
         21, 31, 16, 8, 12, 22, 35, 61, 46, 25, 14, 23, 31, 16, 7, 10, 18, 9, 5, 3)


class DropZone(QPushButton):
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self._dragging = False
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.setMinimumHeight(164)
        self.setCursor(Qt.PointingHandCursor)

    def set_dragging(self, active: bool) -> None:
        self._dragging = bool(active)
        self.update()

    def _is_dragging(self) -> bool:
        if self._dragging:
            return True
        parent = self.parent()
        grand = parent.parent() if parent is not None else None
        return grand is not None and grand.property("dragging") == "true"

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        active = self.underMouse() or self.hasFocus() or self._is_dragging()
        p.setBrush(QColor(TOKENS["accent_wash" if active else "paper_3"]))
        p.setPen(QPen(QColor(TOKENS["accent" if active else "rule"]), 1, Qt.DashLine))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 12, 12)
        x, y = self.width() / 2, self.height() / 2
        ink = QLinearGradient(x - 112, 0, x + 112, 0)
        for pos, color in ((0, "#ff8a70"), (0.5, TOKENS["accent"]), (1, "#fa9270")):
            ink.setColorAt(pos, QColor(color))
        p.setPen(QPen(ink, 3.5, Qt.SolidLine, Qt.RoundCap))
        for i, height in enumerate(_BARS):
            left = x + (i - (len(_BARS) - 1) / 2) * 6
            p.drawLine(QPointF(left, y - 34 - height / 2), QPointF(left, y - 34 + height / 2))
        title, _, note = self.text().partition("\n")
        for text, offset, size, color in ((title, 15, 17, "ink"), (note, 44, 12, "ink_2")):
            font = self.font()
            font.setPixelSize(size)
            font.setBold(text == title)
            p.setFont(font)
            p.setPen(QColor(TOKENS[color]))
            p.drawText(QRectF(4, y + offset - 14, self.width() - 8, 28), Qt.AlignCenter, text)
