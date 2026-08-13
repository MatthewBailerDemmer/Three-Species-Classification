# -*- coding: utf-8 -*-
"""Carousel view: a self-contained widget showing one panel at a time with
Previous/Next navigation and a clickable thumbnail filmstrip. It only knows how
to display panels handed to it; it holds no domain logic."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QWidget, QLabel, QPushButton, QVBoxLayout,
                               QHBoxLayout, QListWidget, QListWidgetItem,
                               QSizePolicy)

from app.views.image_utils import rgb_to_pixmap


class CarouselView(QWidget):
    PLACEHOLDER = "Abra um raster e clique em “Dividir e classificar”."

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmaps: List[QPixmap] = []
        self._current = 0
        self._build_ui()

    # -- UI --------------------------------------------------------------
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        self.image_label = QLabel(self.PLACEHOLDER)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumHeight(420)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.setObjectName("canvas")
        lay.addWidget(self.image_label, 1)

        nav = QHBoxLayout()
        self.btn_prev = QPushButton("◀  Anterior")
        self.btn_prev.clicked.connect(self.prev)
        self.btn_prev.setEnabled(False)
        self.lbl_index = QLabel("—")
        self.lbl_index.setAlignment(Qt.AlignCenter)
        self.lbl_index.setObjectName("indexLabel")
        self.btn_next = QPushButton("Próximo  ▶")
        self.btn_next.clicked.connect(self.next)
        self.btn_next.setEnabled(False)
        nav.addStretch(1)
        nav.addWidget(self.btn_prev)
        nav.addWidget(self.lbl_index)
        nav.addWidget(self.btn_next)
        nav.addStretch(1)
        lay.addLayout(nav)

        self.strip = QListWidget()
        self.strip.setViewMode(QListWidget.IconMode)
        self.strip.setFlow(QListWidget.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setFixedHeight(130)
        self.strip.setIconSize(QSize(150, 100))
        self.strip.setMovement(QListWidget.Static)
        self.strip.setObjectName("strip")
        self.strip.currentRowChanged.connect(self._on_strip)
        lay.addWidget(self.strip)

    # -- public API ------------------------------------------------------
    def clear(self):
        self._pixmaps.clear()
        self._current = 0
        self.strip.clear()
        self.image_label.clear()
        self.image_label.setText(self.PLACEHOLDER)
        self.btn_prev.setEnabled(False)
        self.btn_next.setEnabled(False)
        self.lbl_index.setText("—")

    def add_panel(self, panel_rgb: np.ndarray, caption: str):
        pix = rgb_to_pixmap(panel_rgb)
        self._pixmaps.append(pix)
        thumb = pix.scaled(150, 100, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.strip.addItem(QListWidgetItem(QIcon(thumb), caption))
        if len(self._pixmaps) == 1:
            self._current = 0
            self._show()
            self.btn_prev.setEnabled(True)
            self.btn_next.setEnabled(True)

    def count(self) -> int:
        return len(self._pixmaps)

    # -- navigation ------------------------------------------------------
    def prev(self):
        if self._pixmaps:
            self._current = (self._current - 1) % len(self._pixmaps)
            self._show()

    def next(self):
        if self._pixmaps:
            self._current = (self._current + 1) % len(self._pixmaps)
            self._show()

    def _on_strip(self, row: int):
        if 0 <= row < len(self._pixmaps):
            self._current = row
            self._show()

    # -- rendering -------------------------------------------------------
    def _show(self):
        if not self._pixmaps:
            return
        self._rescale()
        self.lbl_index.setText(f"{self._current + 1} / {len(self._pixmaps)}")
        self.strip.blockSignals(True)
        self.strip.setCurrentRow(self._current)
        self.strip.blockSignals(False)

    def _rescale(self):
        if not self._pixmaps:
            return
        pix: Optional[QPixmap] = self._pixmaps[self._current]
        self.image_label.setPixmap(pix.scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()
