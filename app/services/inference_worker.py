# -*- coding: utf-8 -*-
"""Background inference service: tiles the raster and runs the pipeline on a
worker thread, emitting each finished panel to the UI. Bridges the pure models
(pipeline, raster, rendering) to the Qt world via signals."""

from __future__ import annotations

import traceback
from typing import List

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, Signal

from app.models.detection import Detection, TileResult
from app.models.pipeline import Pipeline
from app.models.raster import iter_tiles, to_uint8_rgb
from app.utils.rendering import build_panel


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

    def stop(self):
        self._stop = True

    def run(self):
        try:
            self._run()
        except Exception:
            self.failed.emit(traceback.format_exc())

    # -- internals -------------------------------------------------------
    def _run(self):
        if True:
            import rasterio
            from rasterio.windows import Window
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
                    arr = src.read(window=Window(c, r, w, h))
                    counted += self._process(to_uint8_rgb(arr), idx, c, r, w, h, total)
            finally:
                src.close()
        else:
            im = Image.open(self.raster_path).convert("RGB")
            full = np.asarray(im)
            H, W = full.shape[:2]
            tiles = list(iter_tiles(W, H, self.tile, self.overlap))
            total = len(tiles)
            counted = 0
            for done, (idx, c, r, w, h) in enumerate(tiles):
                if self._stop:
                    break
                self.progress.emit(done, total, f"Classificando tile {idx + 1}/{total}…")
                tile_rgb = np.ascontiguousarray(full[r:r + h, c:c + w])
                counted += self._process(tile_rgb, idx, c, r, w, h, total)

        self.finished.emit(counted)

    def _process(self, tile_rgb, idx, c, r, w, h, total) -> int:
        dets_local = self.pipeline.infer_tile(
            tile_rgb, self.conf, self.iou, self.resnet_factor)

        # Global-coordinate copies for shapefile / mask export.
        dets_global: List[Detection] = []
        for d in dets_local:
            poly = [(px + c, py + r) for px, py in d.polygon] if d.polygon else None
            dets_global.append(Detection(
                d.x1 + c, d.y1 + r, d.x2 + c, d.y2 + r,
                d.class_id, d.yolo_conf, d.resnet_conf, poly))

        panel = build_panel(tile_rgb, dets_local, idx, total, c, r)
        self.tile_ready.emit(TileResult(idx, c, r, w, h, panel, dets_global))
        return len(dets_global)
