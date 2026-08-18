# -*- coding: utf-8 -*-
"""Small Qt imaging helper (lives in the view layer because it depends on Qt)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap


def rgb_to_pixmap(arr: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(arr)
    h, w, ch = arr.shape
    img = QImage(arr.data, w, h, ch * w, QImage.Format_RGB888)
    return QPixmap.fromImage(img.copy())


def make_thumbnail(tile_rgb: np.ndarray, size: int = 150) -> QPixmap:
    """Small, unannotated preview of a raw tile, for the carousel filmstrip."""
    pix = rgb_to_pixmap(tile_rgb)
    return pix.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
