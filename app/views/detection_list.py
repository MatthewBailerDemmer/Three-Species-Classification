# -*- coding: utf-8 -*-
"""Per-detection review list for the tile currently shown in the carousel:
one row per prediction, with a species dropdown to correct it. See
HANDOFF_gui_revisao_deteccoes.md section 6."""

from __future__ import annotations

from typing import List

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout,
                               QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from app.config import CLASSES, NAO_IDENTIFICAVEL_ID, NAO_IDENTIFICAVEL_LABEL, species_label
from app.models.detection import Detection

COLUMNS = ["Pred ID", "YOLO", "ResNet", "Espécie (revisão)", "Tocado", "Comentário"]
_COMMENT_COL = 5
_SPECIES_OPTIONS = CLASSES + [NAO_IDENTIFICAVEL_LABEL]


class DetectionListPanel(QWidget):
    classChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._all: List[Detection] = []
        self._current_rows: List[Detection] = []
        self._build_ui()

    # -- UI ----------------------------------------------------------------
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)

        filters = QHBoxLayout()
        self.filter_species = QComboBox()
        self.filter_species.addItem("Todas as espécies")
        for i, name in enumerate(CLASSES):
            self.filter_species.addItem(f"{i} - {name}")
        self.filter_species.addItem(NAO_IDENTIFICAVEL_LABEL)
        self.filter_species.currentIndexChanged.connect(self._rebuild)

        self.filter_conf = QDoubleSpinBox()
        self.filter_conf.setRange(0.0, 1.0)
        self.filter_conf.setSingleStep(0.05)
        self.filter_conf.setPrefix("conf. YOLO ≥ ")
        self.filter_conf.valueChanged.connect(self._rebuild)

        self.filter_untouched = QCheckBox("só não tocadas")
        self.filter_untouched.toggled.connect(self._rebuild)

        filters.addWidget(self.filter_species)
        filters.addWidget(self.filter_conf)
        filters.addWidget(self.filter_untouched)
        lay.addLayout(filters)

        self.lbl_count = QLabel("0 detecções")
        self.lbl_count.setObjectName("infoLabel")
        lay.addWidget(self.lbl_count)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        # Only the "Comentário" column is meant to be edited in place (double-
        # click); every other cell's item has Qt.ItemIsEditable stripped in
        # _rebuild so this table-wide trigger doesn't let them be touched.
        self.table.setEditTriggers(QTableWidget.DoubleClicked)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        self.table.itemChanged.connect(self._on_item_changed)
        lay.addWidget(self.table, 1)

    # -- public API ----------------------------------------------------------
    def set_detections(self, dets: List[Detection]):
        """Called whenever the carousel switches to a different tile."""
        self._all = list(dets)
        self._rebuild()

    # -- internals -----------------------------------------------------------
    def _filtered(self) -> List[Detection]:
        out = self._all
        idx = self.filter_species.currentIndex()
        if idx == 1 + len(CLASSES):                      # last entry = "não identificável"
            out = [d for d in out if d.class_id == NAO_IDENTIFICAVEL_ID]
        elif idx > 0:
            out = [d for d in out if d.class_id == idx - 1]
        min_conf = self.filter_conf.value()
        if min_conf > 0:
            out = [d for d in out if d.yolo_conf >= min_conf]
        if self.filter_untouched.isChecked():
            out = [d for d in out if not d.touched]
        return out

    @staticmethod
    def _option_index(class_id: int) -> int:
        if class_id == NAO_IDENTIFICAVEL_ID:
            return len(CLASSES)
        if 0 <= class_id < len(CLASSES):
            return class_id
        return 0

    def _on_species_changed(self, det: Detection, option_index: int):
        det.class_id = NAO_IDENTIFICAVEL_ID if option_index == len(CLASSES) else option_index
        det.touched = True
        self.classChanged.emit()
        # Defer: rebuilding now would destroy the QComboBox mid-signal.
        QTimer.singleShot(0, self._rebuild)

    def _on_item_changed(self, item: QTableWidgetItem):
        if item.column() != _COMMENT_COL:
            return
        row = item.row()
        if 0 <= row < len(self._current_rows):
            self._current_rows[row].comment = item.text()

    @staticmethod
    def _readonly_item(text: str) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        return item

    def _rebuild(self, *_args):
        dets = self._filtered()
        self._current_rows = dets
        suffix = f" de {len(self._all)}" if len(dets) != len(self._all) else ""
        self.lbl_count.setText(f"{len(dets)} detecções{suffix}")

        # setItem() below fires itemChanged -- block it or _on_item_changed
        # would read comments back into the wrong (mid-rebuild) rows.
        self.table.blockSignals(True)
        self.table.setRowCount(len(dets))
        for row, d in enumerate(dets):
            self.table.setItem(row, 0, self._readonly_item(d.pred_id))

            yolo_txt = f"{species_label(d.yolo_class_id)} ({d.yolo_conf:.2f})"
            self.table.setItem(row, 1, self._readonly_item(yolo_txt))

            if 0 <= d.resnet_class_id < len(CLASSES):
                resnet_txt = f"{species_label(d.resnet_class_id)} ({d.resnet_conf:.2f})"
            else:
                resnet_txt = "—"
            self.table.setItem(row, 2, self._readonly_item(resnet_txt))

            combo = QComboBox()
            combo.addItems(_SPECIES_OPTIONS)
            combo.setCurrentIndex(self._option_index(d.class_id))
            combo.currentIndexChanged.connect(
                lambda i, det=d: self._on_species_changed(det, i))
            self.table.setCellWidget(row, 3, combo)

            touched_item = self._readonly_item("✓" if d.touched else "")
            touched_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 4, touched_item)

            comment_item = QTableWidgetItem(d.comment)
            comment_item.setToolTip("Duplo clique para editar o comentário.")
            self.table.setItem(row, _COMMENT_COL, comment_item)
        self.table.blockSignals(False)
