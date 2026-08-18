# -*- coding: utf-8 -*-
"""Carousel view: navigates tiles (Previous/Next + thumbnail filmstrip) and
hosts the ComparisonView (ground truth | predictions) for whichever tile is
currently shown. It holds tile data and ground truth only to feed the
renderer and the detection list -- no detection/GT logic of its own."""

from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import Qt, QSize, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QWidget, QLabel, QPushButton, QVBoxLayout,
                               QHBoxLayout, QListWidget, QListWidgetItem,
                               QSizePolicy)

from app.config import NAO_IDENTIFICAVEL_ID
from app.models.detection import Detection, TileResult
from app.models.ground_truth import gt_geom_to_local_px, select_gt_for_tile, tile_polygon
from app.views.comparison_view import ComparisonView
from app.views.image_utils import make_thumbnail


class CarouselView(QWidget):
    PLACEHOLDER = "Abra um raster e clique em “Dividir e classificar”."
    tileChanged = Signal(list)     # List[Detection] of the tile now shown

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tiles: List[TileResult] = []
        self._current = 0
        self._gt_gdf = None
        self._gt_transform = None
        self._orto = ""
        self._manual_counter = 0
        self._build_ui()

    # -- UI ------------------------------------------------------------
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        self.comparison = ComparisonView()
        self.placeholder_label = QLabel(self.PLACEHOLDER)
        self.placeholder_label.setAlignment(Qt.AlignCenter)
        self.placeholder_label.setMinimumHeight(420)
        self.placeholder_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.placeholder_label.setObjectName("canvas")
        lay.addWidget(self.placeholder_label, 1)
        lay.addWidget(self.comparison, 1)
        self.comparison.hide()
        self.comparison.boxDrawn.connect(self._on_box_drawn)
        self.comparison.geometryChanged.connect(self.refresh_current)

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
        self.strip.setFixedHeight(100)
        self.strip.setIconSize(QSize(120, 80))
        self.strip.setMovement(QListWidget.Static)
        self.strip.setObjectName("strip")
        self.strip.currentRowChanged.connect(self._on_strip)
        lay.addWidget(self.strip)

    # -- public API ------------------------------------------------------
    def clear(self):
        self._tiles.clear()
        self._current = 0
        self._manual_counter = 0
        self.strip.clear()
        self.comparison.clear()
        self.comparison.hide()
        self.placeholder_label.setText(self.PLACEHOLDER)
        self.placeholder_label.show()
        self.btn_prev.setEnabled(False)
        self.btn_next.setEnabled(False)
        self.lbl_index.setText("—")
        self.tileChanged.emit([])

    def set_orto(self, orto_stem: str):
        """Name used for pred_id/tile_id bookkeeping on manually-added boxes
        -- set by the controller once the raster is known (open_raster)."""
        self._orto = orto_stem

    def add_tile(self, tile_result: TileResult, caption: str):
        self._tiles.append(tile_result)
        thumb = make_thumbnail(tile_result.tile_rgb)
        self.strip.addItem(QListWidgetItem(QIcon(thumb), caption))
        if len(self._tiles) == 1:
            self._current = 0
            self.placeholder_label.hide()
            self.comparison.show()
            self._show()
            self.btn_prev.setEnabled(True)
            self.btn_next.setEnabled(True)

    def count(self) -> int:
        return len(self._tiles)

    def set_ground_truth(self, gdf, transform):
        """gdf may be None to clear it. Re-renders the tile on screen so the
        effect is immediate."""
        self._gt_gdf = gdf
        self._gt_transform = transform
        self._show()

    def refresh_current(self, *_args):
        """Redraw the current tile without navigating -- used after a
        dropdown edit changes a detection's class."""
        self._show()

    # -- navigation ------------------------------------------------------
    def prev(self):
        if self._tiles:
            self._current = (self._current - 1) % len(self._tiles)
            self._show()

    def next(self):
        if self._tiles:
            self._current = (self._current + 1) % len(self._tiles)
            self._show()

    def _on_strip(self, row: int):
        if 0 <= row < len(self._tiles):
            self._current = row
            self._show()

    # -- manual detections -------------------------------------------------
    def _on_box_drawn(self, x1: float, y1: float, x2: float, y2: float):
        """A box was hand-drawn on the predictions panel (add mode). Species
        starts unset ("Não identificável") -- the reviewer picks it from the
        same dropdown used for every other detection, in DetectionListPanel."""
        if not self._tiles:
            return
        tr = self._tiles[self._current]
        self._manual_counter += 1
        det = Detection(
            x1 + tr.col_off, y1 + tr.row_off, x2 + tr.col_off, y2 + tr.row_off,
            class_id=NAO_IDENTIFICAVEL_ID, yolo_conf=0.0, resnet_conf=0.0,
            yolo_class_id=-1, resnet_class_id=-1, pred_class_id=NAO_IDENTIFICAVEL_ID,
            pred_id=f"M{self._manual_counter:05d}", orto=self._orto,
            tile_id=f"y{tr.row_off}_x{tr.col_off}", det_idx=len(tr.detections))
        tr.detections.append(det)
        self._show()

    # -- rendering -------------------------------------------------------
    def _show(self):
        if not self._tiles:
            return
        tr = self._tiles[self._current]

        gt_loaded = self._gt_gdf is not None
        gt_features = []
        if gt_loaded:
            poly = tile_polygon(self._gt_transform, tr.row_off, tr.col_off, tr.width)
            subset = select_gt_for_tile(self._gt_gdf, poly)
            for _, row in subset.iterrows():
                rings = gt_geom_to_local_px(
                    row.geometry, self._gt_transform, tr.col_off, tr.row_off)
                gt_features.append((int(row["cls"]), rings))

        pred_features = []
        for d in tr.detections:
            x1, y1 = d.x1 - tr.col_off, d.y1 - tr.row_off
            x2, y2 = d.x2 - tr.col_off, d.y2 - tr.row_off
            poly = ([(px - tr.col_off, py - tr.row_off) for px, py in d.polygon]
                    if d.polygon else None)
            pred_features.append((d, x1, y1, x2, y2, poly))

        self.comparison.set_tile(tr.tile_rgb, gt_features, pred_features, gt_loaded,
                                 col_off=tr.col_off, row_off=tr.row_off)

        self.lbl_index.setText(f"{self._current + 1} / {len(self._tiles)}")
        self.strip.blockSignals(True)
        self.strip.setCurrentRow(self._current)
        self.strip.blockSignals(False)
        self.tileChanged.emit(tr.detections)
