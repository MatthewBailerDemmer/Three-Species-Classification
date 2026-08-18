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
                               QCheckBox, QStyle, QSplitter, QInputDialog,
                               QComboBox)

from app.config import RASTER_EXTS
from app.views.carousel import CarouselView
from app.views.detection_list import DetectionListPanel
from app.views.styles import STYLESHEET


class MainWindow(QMainWindow):
    openRequested = Signal()
    settingsRequested = Signal()
    runRequested = Signal()
    exportRequested = Signal()
    gtRequested = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Classificação de Espécies Arbóreas — ArcGIS")
        self.resize(1760, 1040)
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
        self.btn_gt = QPushButton("  Ground truth…")
        self.btn_gt.setIcon(self.style().standardIcon(QStyle.SP_FileDialogContentsView))
        self.btn_gt.clicked.connect(self.gtRequested)
        self.btn_settings = QPushButton("  Modelo…")
        self.btn_settings.setIcon(self.style().standardIcon(QStyle.SP_FileDialogDetailedView))
        self.btn_settings.clicked.connect(self.settingsRequested)
        top.addWidget(self.btn_open)
        top.addWidget(self.lbl_file, 1)
        top.addWidget(self.btn_gt)
        top.addWidget(self.btn_settings)
        root.addLayout(top)

        self.lbl_info = QLabel("")
        self.lbl_info.setObjectName("infoLabel")
        root.addWidget(self.lbl_info)

        self.lbl_gt = QLabel("Nenhum shapefile de ground truth selecionado.")
        self.lbl_gt.setObjectName("gtLabel")
        root.addWidget(self.lbl_gt)

        # action row
        actions = QHBoxLayout()
        self.btn_run = QPushButton("  Dividir e classificar")
        self.btn_run.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.btn_run.clicked.connect(self.runRequested)
        self.btn_run.setEnabled(False)
        self.btn_export = QPushButton("  Exportar predições revisadas")
        self.btn_export.setIcon(self.style().standardIcon(QStyle.SP_DialogSaveButton))
        self.btn_export.clicked.connect(self.exportRequested)
        self.btn_export.setEnabled(False)
        self.export_format = QComboBox()
        self.export_format.addItems(["Shapefile (.shp)", "GeoPackage (.gpkg)"])
        self.chk_mask = QCheckBox("+ raster de máscara (.tif)")
        self.chk_mask.setToolTip(
            "Também grava um GeoTIFF do tamanho/CRS/grade da imagem original,\n"
            "com o índice da espécie em cada pixel — reconstrói a imagem como máscara.")
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.setFormat("%p%")
        actions.addWidget(self.btn_run)
        actions.addWidget(self.btn_export)
        actions.addWidget(self.export_format)
        actions.addWidget(self.chk_mask)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)

        self.lbl_status = QLabel("Pronto.")
        self.lbl_status.setObjectName("statusLabel")
        root.addWidget(self.lbl_status)

        # viewer: comparison panels (left) + per-detection review list (right)
        viewer = QFrame()
        viewer.setObjectName("viewer")
        vlay = QVBoxLayout(viewer)
        splitter = QSplitter()
        self.carousel = CarouselView()
        self.detection_list = DetectionListPanel()
        splitter.addWidget(self.carousel)
        splitter.addWidget(self.detection_list)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([1150, 450])
        vlay.addWidget(splitter)
        root.addWidget(viewer, 1)

        self.carousel.tileChanged.connect(self.detection_list.set_detections)
        self.detection_list.classChanged.connect(self.carousel.refresh_current)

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

    def export_driver(self) -> str:
        return "GPKG" if self.export_format.currentIndex() == 1 else "ESRI Shapefile"

    def set_gt_info(self, text: str):
        self.lbl_gt.setText(text)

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

    def ask_gt_path(self) -> str:
        path, _ = QFileDialog.getOpenFileName(
            self, "Selecionar shapefile de ground truth", "",
            "Shapefile (*.shp);;GeoPackage (*.gpkg)")
        return path

    def ask_epsg(self) -> int:
        """.prj missing -> ask for the EPSG code by hand; never assume one."""
        val, ok = QInputDialog.getInt(
            self, "CRS desconhecido",
            "O shapefile não tem .prj (CRS desconhecido).\n"
            "Informe o código EPSG (ex.: 31982 para SIRGAS 2000 / UTM 22S):",
            31982, 1, 999999)
        return val if ok else 0

    def ask_species_column(self, columns) -> str:
        col, ok = QInputDialog.getItem(
            self, "Coluna de espécie",
            "Não foi possível identificar automaticamente a coluna de espécie.\n"
            "Selecione qual coluna contém a classe:",
            [str(c) for c in columns], 0, False)
        return col if ok else ""

    def info(self, title: str, msg: str):
        QMessageBox.information(self, title, msg)

    def warn(self, title: str, msg: str):
        QMessageBox.warning(self, title, msg)

    def error(self, title: str, msg: str):
        QMessageBox.critical(self, title, msg)
