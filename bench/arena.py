#!/usr/bin/env python3
"""Interactive PyQt6 dark-UI test arena for safe end-to-end fast-cu benchmarking.

Tests without touching any of the user's real applications:
1. Panel-shift resilience (toggling the top collapsible box shifts buttons down +48 px)
2. Layout-independent typing (verifies exact German umlauts & symbols: äöüß.-/)
3. Pointer stroke accuracy (drawing inside the canvas box marks Stroke PASS)
4. Automatic JSON score output to bench/results/arena_last.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

EXPECTED_TEXT = "äöüß.-/ 19.99"
OUT_FILE = Path(__file__).resolve().parent / "results" / "arena_last.json"


class StrokeCanvas(QWidget):
    """Simple dark drawing pad that tracks total stroke points."""

    def __init__(self, on_change) -> None:
        super().__init__()
        self.setFixedSize(280, 140)
        self._lines: list[list[QPoint]] = []
        self._on_change = on_change
        self.point_count = 0

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(34, 36, 44))
        p.setPen(QPen(QColor(90, 96, 114), 2))
        p.drawRect(self.rect().adjusted(1, 1, -1, -1))
        p.setPen(QPen(QColor(255, 130, 30), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for pts in self._lines:
            for i in range(1, len(pts)):
                p.drawLine(pts[i - 1], pts[i])

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pt = event.position().toPoint()
            self._lines.append([pt])
            self.point_count += 1
            self.update()
            self._on_change()

    def mouseMoveEvent(self, event) -> None:
        if self._lines and event.buttons() & Qt.MouseButton.LeftButton:
            self._lines[-1].append(event.position().toPoint())
            self.point_count += 1
            self.update()
            self._on_change()


class FastCuArena(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("fast-cu Arena")
        self.setStyleSheet(
            """
            QWidget { background: #262830; color: #eef1f6; font-size: 13px; }
            QPushButton { background: #3b4050; border: 1px solid #565d73; border-radius: 6px; padding: 6px 12px; }
            QPushButton:hover { background: #4a5166; }
            QLineEdit { background: #1e2028; border: 1px solid #565d73; border-radius: 5px; padding: 5px 8px; }
            QLabel#badge { font-weight: 700; }
            """
        )
        self._panel_open = False
        self._target_clicked = False
        self._started_at = time.time()

        root = QVBoxLayout(self)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("fast-cu E2E Arena")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        header.addWidget(title)
        header.addStretch(1)
        self._toggle_btn = QPushButton("Toggle Panel")
        self._toggle_btn.clicked.connect(self._toggle_panel)
        header.addWidget(self._toggle_btn)
        root.addLayout(header)

        self._extra_panel = QLabel("Extra Panel Open (+48 px shift)")
        self._extra_panel.setFixedHeight(48)
        self._extra_panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._extra_panel.setStyleSheet("background: #333745; border-radius: 6px; color: #ffd166;")
        self._extra_panel.setVisible(False)
        root.addWidget(self._extra_panel)

        row_input = QHBoxLayout()
        row_input.addWidget(QLabel("Text Test:"))
        self._input = QLineEdit()
        self._input.setPlaceholderText(EXPECTED_TEXT)
        self._input.textChanged.connect(self._update_score)
        row_input.addWidget(self._input)
        root.addLayout(row_input)

        row_action = QHBoxLayout()
        self._action_btn = QPushButton("Confirm Target")
        self._action_btn.clicked.connect(self._on_target_click)
        row_action.addWidget(self._action_btn)
        self._status_lbl = QLabel("Click: - | Text: - | Stroke: -")
        self._status_lbl.setObjectName("badge")
        row_action.addWidget(self._status_lbl)
        root.addLayout(row_action)

        root.addWidget(QLabel("Draw Stroke Below:"))
        self._canvas = StrokeCanvas(self._update_score)
        root.addWidget(self._canvas)

        self._update_score()

    def _toggle_panel(self) -> None:
        self._panel_open = not self._panel_open
        self._extra_panel.setVisible(self._panel_open)
        self.adjustSize()
        self._update_score()

    def _on_target_click(self) -> None:
        self._target_clicked = True
        self._update_score()

    def _update_score(self) -> None:
        text_ok = self._input.text() == EXPECTED_TEXT
        stroke_ok = self._canvas.point_count >= 5
        click_ok = self._target_clicked
        self._status_lbl.setText(
            f"Click: {'OK' if click_ok else '-'} | Text: {'OK' if text_ok else '-'} | Stroke: {'OK' if stroke_ok else '-'}"
        )
        try:
            OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
            OUT_FILE.write_text(
                json.dumps(
                    {
                        "panel_open": self._panel_open,
                        "click_ok": click_ok,
                        "text_ok": text_ok,
                        "text_value": self._input.text(),
                        "stroke_ok": stroke_ok,
                        "stroke_points": self._canvas.point_count,
                        "elapsed_s": round(time.time() - self._started_at, 2),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass


def main() -> None:
    app = QApplication(sys.argv)
    win = FastCuArena()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
