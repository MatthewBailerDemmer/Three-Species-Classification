# -*- coding: utf-8 -*-
"""Plain domain data structures (no Qt, no heavy deps)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Detection:
    """A single crown detection. Coordinates are pixels in whatever space the
    object currently lives in (tile-local while drawing, global for export)."""
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    yolo_conf: float
    resnet_conf: float
    polygon: Optional[List[Tuple[float, float]]] = None  # optional seg. ring


@dataclass
class TileResult:
    index: int
    col_off: int
    row_off: int
    width: int
    height: int
    panel_rgb: np.ndarray                       # rendered panel for the carousel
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

    def clear_results(self):
        self.results = []

    def all_detections(self) -> List[Detection]:
        out: List[Detection] = []
        for tr in self.results:
            out.extend(tr.detections)
        return out
