# -*- coding: utf-8 -*-
"""Main window (view). Builds the chrome around the carousel and exposes:
  * intent signals the controller connects to (open/settings/run/export)
  * update methods the controller calls to reflect state
  * thin dialog helpers so all Qt dialogs stay in the view layer
It contains no domain logic."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QMainWindow, QWidget, QLabel, QPushButton,
                               QFileDialog, QVBoxLayout, QHBoxLayout,
                               QSizePolicy, QProgressBar, QMessageBox, QFrame,
                               QCheckBox, QStyle)

from app.config import RASTER_EXTS
from app.views.carousel import CarouselView
from app.views.styles import STYLESHEET


class MainWindow(QMainWindow):
    openRequested = Signal()
    settingsRequested = Signal()
    runRequested = Signal()
    exportRequested = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Classificação de Espécies Arbóreas — ArcGIS")
        self.resize(1360, 900)
        self._build_ui()
        self.setStyleSheet(STYLESHEET)

    # -- construction ----------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # top bar
        top = QHBoxLayout()
        self.btn_open = QPushButton("  Abrir raster ArcGIS…")
        self.btn_open.setIcon(self.style().standardIcon(QStyle.SP_DirOpenIcon))
        self.btn_open.clicked.connect(self.openRequested)
        self.lbl_file = QLabel("Nenhum arquivo selecionado.")
        self.lbl_file.setObjectName("fileLabel")
        self.lbl_file.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.btn_settings = QPushButton("  Modelo…")
        self.btn_settings.setIcon(self.style().standardIcon(QStyle.SP_FileDialogDetailedView))
        self.btn_settings.clicked.connect(self.settingsRequested)
        top.addWidget(self.btn_open)
        top.addWidget(self.lbl_file, 1)
        top.addWidget(self.btn_settings)
        root.addLayout(top)

        self.lbl_info = QLabel("")
        self.lbl_info.setObjectName("infoLabel")
        root.addWidget(self.lbl_info)

        # action row
        actions = QHBoxLayout()
        self.btn_run = QPushButton("  Dividir e classificar")
        self.btn_run.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.btn_run.clicked.connect(self.runRequested)
        self.btn_run.setEnabled(False)
        self.btn_export = QPushButton("  Gerar shapefiles (máscaras)")
        self.btn_export.setIcon(self.style().standardIcon(QStyle.SP_DialogSaveButton))
        self.btn_export.clicked.connect(self.exportRequested)
        self.btn_export.setEnabled(False)
        self.chk_mask = QCheckBox("+ raster de máscara (.tif)")
        self.chk_mask.setToolTip(
            "Também grava um GeoTIFF do tamanho/CRS/grade da imagem original,\n"
            "com o índice da espécie em cada pixel — reconstrói a imagem como máscara.")
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.setFormat("%p%")
        actions.addWidget(self.btn_run)
        actions.addWidget(self.btn_export)
        actions.addWidget(self.chk_mask)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)

        self.lbl_status = QLabel("Pronto.")
        self.lbl_status.setObjectName("statusLabel")
        root.addWidget(self.lbl_status)

        # viewer
        viewer = QFrame()
        viewer.setObjectName("viewer")
        vlay = QVBoxLayout(viewer)
        self.carousel = CarouselView()
        vlay.addWidget(self.carousel)
        root.addWidget(viewer, 1)

        self.setCentralWidget(central)

    # -- state updates (called by controller) ---------------------------
    def set_file(self, text: str):
        self.lbl_file.setText(text)

    def set_info(self, text: str):
        self.lbl_info.setText(text)

    def set_status(self, text: str):
        self.lbl_status.setText(text)

    def enable_run(self, on: bool):
        self.btn_run.setEnabled(on)

    def enable_export(self, on: bool):
        self.btn_export.setEnabled(on)

    def mask_checked(self) -> bool:
        return self.chk_mask.isChecked()

    def set_busy(self, busy: bool, has_raster: bool):
        self.btn_run.setEnabled(not busy and has_raster)
        self.btn_open.setEnabled(not busy)
        self.btn_settings.setEnabled(not busy)

    # progress helpers
    def progress_indeterminate(self):
        self.progress.setRange(0, 0)

    def progress_set(self, done: int, total: int):
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(done)

    def progress_done(self):
        self.progress.setRange(0, 1)
        self.progress.setValue(1)

    # -- dialog helpers (keep all Qt dialogs in the view) ---------------
    def ask_open_path(self) -> str:
        path, _ = QFileDialog.getOpenFileName(
            self, "Selecionar raster ArcGIS / ArcMap", "",
            f"Rasters ({RASTER_EXTS});;Todos os arquivos (*)")
        return path

    def ask_output_dir(self, start: str = "") -> str:
        return QFileDialog.getExistingDirectory(
            self, "Pasta de saída dos shapefiles", start)

    def info(self, title: str, msg: str):
        QMessageBox.information(self, title, msg)

    def warn(self, title: str, msg: str):
        QMessageBox.warning(self, title, msg)

    def error(self, title: str, msg: str):
        QMessageBox.critical(self, title, msg)
