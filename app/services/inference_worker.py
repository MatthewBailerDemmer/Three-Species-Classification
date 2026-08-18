# -*- coding: utf-8 -*-
"""Background inference service: tiles the raster and runs the pipeline on a
worker thread, emitting each finished tile to the UI. Bridges the pure models
(pipeline, raster) to the Qt world via signals."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import List

import numpy as np
from PySide6.QtCore import QObject, Signal

from app.config import BANDAS_RGB
from app.models.detection import Detection, TileResult
from app.models.pipeline import Pipeline
from app.models.raster import iter_tiles, normalizar_tile


class InferenceWorker(QObject):
    progress = Signal(int, int, str)     # done, total, message
    tile_ready = Signal(object)          # TileResult
    finished = Signal(int)               # total detections
    failed = Signal(str)

    def __init__(self, raster_path: str, pipeline: Pipeline, tile: int,
                 overlap: int, conf: float, iou: float, resnet_factor: float):
        super().__init__()
        self.raster_path = raster_path
        self.pipeline = pipeline
        self.tile = tile
        self.overlap = overlap
        self.conf = conf
        self.iou = iou
        self.resnet_factor = resnet_factor
        self._stop = False
        self._pred_counter = 1           # sequential pred_id across the whole run

    def stop(self):
        self._stop = True

    def run(self):
        try:
            self._run()
        except Exception:
            self.failed.emit(traceback.format_exc())

    # -- internals -------------------------------------------------------
    def _run(self):
        import rasterio
        from rasterio.windows import Window

        orto = Path(self.raster_path).stem
        src = rasterio.open(self.raster_path)
        try:
            tiles = list(iter_tiles(src.width, src.height, self.tile, self.overlap))
            total = len(tiles)
            counted = 0
            for done, (idx, c, r, w, h) in enumerate(tiles):
                if self._stop:
                    break
                self.progress.emit(done, total,
                                   f"Lendo e classificando tile {idx + 1}/{total}…")
                arr = src.read(indexes=BANDAS_RGB, window=Window(c, r, w, h))
                tile_rgb = normalizar_tile(arr)
                if np.mean(tile_rgb) < 5:        # dark tile, matches the notebook
                    continue
                counted += self._process(tile_rgb, idx, c, r, w, h, total, orto)
        finally:
            src.close()

        self.finished.emit(counted)

    def _process(self, tile_rgb, idx, c, r, w, h, total, orto) -> int:
        dets_local = self.pipeline.infer_tile(
            tile_rgb, self.conf, self.iou, self.resnet_factor)

        tile_id = f"y{r}_x{c}"
        for det_idx, d in enumerate(dets_local):
            d.orto = orto
            d.tile_id = tile_id
            d.det_idx = det_idx
            d.pred_id = f"P{self._pred_counter:05d}"
            self._pred_counter += 1

        # Global-coordinate copies for shapefile / mask export.
        dets_global: List[Detection] = []
        for d in dets_local:
            poly = [(px + c, py + r) for px, py in d.polygon] if d.polygon else None
            dets_global.append(Detection(
                d.x1 + c, d.y1 + r, d.x2 + c, d.y2 + r,
                d.class_id, d.yolo_conf, d.resnet_conf, poly,
                yolo_class_id=d.yolo_class_id, resnet_class_id=d.resnet_class_id,
                pred_class_id=d.pred_class_id, pred_id=d.pred_id, orto=d.orto,
                tile_id=d.tile_id, det_idx=d.det_idx, touched=d.touched,
                comment=d.comment))

        self.tile_ready.emit(TileResult(idx, c, r, w, h, tile_rgb, dets_global))
        return len(dets_global)
