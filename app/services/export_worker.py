# -*- coding: utf-8 -*-
"""Background export service: writes shapefiles (and optionally the mask raster)
off the UI thread by delegating to the pure exporter model."""

from __future__ import annotations

import traceback
from typing import List, Optional

from PySide6.QtCore import QObject, Signal

from app.models.detection import Detection
from app.models.exporter import write_shapefiles, write_mask_raster


class ExportWorker(QObject):
    finished = Signal(str, str)   # output folder, mask_path ("" if none)
    failed = Signal(str)

    def __init__(self, detections: List[Detection], transform, crs,
                 out_dir: str, gt_path: Optional[str] = None, gt_gdf=None,
                 driver: str = "ESRI Shapefile", per_class: bool = True,
                 raster_size=None, write_raster_mask: bool = False):
        super().__init__()
        self.detections = detections
        self.transform = transform
        self.crs = crs
        self.out_dir = out_dir
        self.gt_path = gt_path
        self.gt_gdf = gt_gdf
        self.driver = driver
        self.per_class = per_class
        self.raster_size = raster_size
        self.write_raster_mask = write_raster_mask

    def run(self):
        try:
            write_shapefiles(self.detections, self.transform, self.crs,
                             self.out_dir, gt_path=self.gt_path, gt_gdf=self.gt_gdf,
                             driver=self.driver, per_class=self.per_class)
            mask_path: Optional[str] = None
            if self.write_raster_mask:
                mask_path = write_mask_raster(
                    self.detections, self.transform, self.crs,
                    self.raster_size, self.out_dir)
            self.finished.emit(self.out_dir, mask_path or "")
        except Exception:
            self.failed.emit(traceback.format_exc())
