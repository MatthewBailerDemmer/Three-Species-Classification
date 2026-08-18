# -*- coding: utf-8 -*-
"""Plain domain data structures (no Qt, no heavy deps)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Detection:
    """A single crown detection. Coordinates are pixels in whatever space the
    object currently lives in (tile-local while drawing, global for export).

    `class_id` is the EDITABLE / effective class: it drives map symbology and
    is what gets exported as cls_final/esp_final. It starts out equal to
    `pred_class_id` and is mutated in place by the review dropdown -- see
    app/views/detection_list.py. `-1` is the NAO_IDENTIFICAVEL_ID sentinel."""
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    yolo_conf: float
    resnet_conf: float
    polygon: Optional[List[Tuple[float, float]]] = None  # optional seg. ring

    yolo_class_id: int = -1      # raw YOLO class, informational
    resnet_class_id: int = -1    # raw ResNet class, informational
    pred_class_id: int = -1      # model output frozen at inference time (esp_pred)
    pred_id: str = ""            # "P00001", frozen once assigned
    orto: str = ""
    tile_id: str = ""            # "y2048_x3072"
    det_idx: int = -1
    touched: bool = False        # user interacted with the review dropdown
    comment: str = ""            # free-text reviewer note, exported to the CSV


@dataclass
class TileResult:
    index: int
    col_off: int
    row_off: int
    width: int
    height: int
    tile_rgb: np.ndarray                         # normalized tile image, no annotations
    detections: List[Detection] = field(default_factory=list)  # GLOBAL px coords


@dataclass
class RasterInfo:
    width: int = 0
    height: int = 0
    count: int = 0
    transform: object = None                    # rasterio Affine or None
    crs: object = None                          # rasterio CRS or None
    georeferenced: bool = False
    error: str = ""

    @property
    def size(self) -> Optional[Tuple[int, int]]:
        return (self.width, self.height) if self.width and self.height else None


@dataclass
class AppState:
    """Mutable application state owned by the controller."""
    raster_path: Optional[str] = None
    transform: object = None
    crs: object = None
    raster_size: Optional[Tuple[int, int]] = None
    results: List[TileResult] = field(default_factory=list)
    gt_gdf: object = None                # GeoDataFrame[cls, geometry] or None
    gt_path: Optional[str] = None

    def clear_results(self):
        self.results = []

    def all_detections(self) -> List[Detection]:
        out: List[Detection] = []
        for tr in self.results:
            out.extend(tr.detections)
        return out
