# -*- coding: utf-8 -*-
"""Model / pipeline settings dialog (view). Reads and writes a QSettings passed
in by the controller."""

from __future__ import annotations

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (QDialog, QWidget, QLineEdit, QDoubleSpinBox,
                               QSpinBox, QComboBox, QFormLayout, QHBoxLayout,
                               QDialogButtonBox, QToolButton, QFileDialog)

from app.config import (DEFAULT_YOLO, DEFAULT_RESNET, DEFAULT_CONF, DEFAULT_IOU,
                        DEFAULT_RESNET_FACTOR, TILE_DEFAULT, OVERLAP_DEFAULT)


class SettingsDialog(QDialog):
    def __init__(self, parent, s: QSettings):
        super().__init__(parent)
        self.setWindowTitle("Configurações do modelo")
        self.s = s
        form = QFormLayout(self)

        self.yolo_edit = QLineEdit(s.value("yolo_path", DEFAULT_YOLO))
        self.resnet_edit = QLineEdit(s.value("resnet_path", DEFAULT_RESNET))
        form.addRow("Pesos YOLO (.pt):", self._with_browse(self.yolo_edit, "*.pt"))
        form.addRow("Pesos ResNet (.pth):", self._with_browse(self.resnet_edit, "*.pth *.pt"))

        self.device = QComboBox()
        self.device.addItems(["auto", "cpu", "cuda"])
        self.device.setCurrentText(s.value("device", "auto"))
        form.addRow("Dispositivo:", self.device)

        self.conf = QDoubleSpinBox(); self.conf.setRange(0.01, 1.0); self.conf.setSingleStep(0.05)
        self.conf.setValue(float(s.value("conf", DEFAULT_CONF)))
        form.addRow("Confiança YOLO:", self.conf)

        self.iou = QDoubleSpinBox(); self.iou.setRange(0.05, 1.0); self.iou.setSingleStep(0.05)
        self.iou.setValue(float(s.value("iou", DEFAULT_IOU)))
        form.addRow("IoU (NMS YOLO):", self.iou)

        self.factor = QDoubleSpinBox(); self.factor.setRange(1.0, 2.0); self.factor.setSingleStep(0.05)
        self.factor.setValue(float(s.value("resnet_factor", DEFAULT_RESNET_FACTOR)))
        form.addRow("Fator ResNet vence YOLO:", self.factor)

        self.tile = QSpinBox(); self.tile.setRange(256, 4096); self.tile.setSingleStep(256)
        self.tile.setValue(int(s.value("tile", TILE_DEFAULT)))
        form.addRow("Tamanho do tile (px):", self.tile)

        self.overlap = QSpinBox(); self.overlap.setRange(0, 1024); self.overlap.setSingleStep(32)
        self.overlap.setValue(int(s.value("overlap", OVERLAP_DEFAULT)))
        form.addRow("Sobreposição (px):", self.overlap)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def _with_browse(self, edit: QLineEdit, filt: str) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w); lay.setContentsMargins(0, 0, 0, 0)
        btn = QToolButton(); btn.setText("…")

        def pick():
            p, _ = QFileDialog.getOpenFileName(self, "Selecionar arquivo", "", filt)
            if p:
                edit.setText(p)

        btn.clicked.connect(pick)
        lay.addWidget(edit); lay.addWidget(btn)
        return w

    def save(self):
        self.s.setValue("yolo_path", self.yolo_edit.text())
        self.s.setValue("resnet_path", self.resnet_edit.text())
        self.s.setValue("device", self.device.currentText())
        self.s.setValue("conf", self.conf.value())
        self.s.setValue("iou", self.iou.value())
        self.s.setValue("resnet_factor", self.factor.value())
        self.s.setValue("tile", self.tile.value())
        self.s.setValue("overlap", self.overlap.value())
