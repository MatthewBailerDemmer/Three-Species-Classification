# -*- coding: utf-8 -*-
"""Application-wide configuration: domain constants. This module has NO Qt
dependency so it can be imported from every layer (models, services, views)."""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------- domain -----

TILE_DEFAULT = 1024
OVERLAP_DEFAULT = 256            # matches the notebook's OVERLAP
BANDAS_RGB = [1, 2, 3]           # 1-based rasterio band indices, RGB only

CLASSES = ["Sem folhas", "Araucária", "Palmeira", "Vassourão", "Jacatirão", "Licurana"]

# Sentinel class for predictions a reviewer marks as not distinguishable in
# RGB. Not a training class -- never written as cls_final's numeric part
# beyond this sentinel, only as a species-name marker for later exclusion.
NAO_IDENTIFICAVEL_ID = -1
NAO_IDENTIFICAVEL_LABEL = "Não identificável"

# Colour per class index, as (R, G, B).
CORES = {
    0: (255, 60, 60),
    1: (0, 255, 0),
    2: (255, 220, 0),
    3: (255, 120, 255),
    4: (90, 90, 255),
    5: (170, 0, 255),
}

# Project root, so default weight paths resolve regardless of the process's cwd.
BASE_DIR = Path(__file__).resolve().parent.parent

# Defaults taken from the original notebook.
DEFAULT_YOLO = str(BASE_DIR / "app/yolo_results/yolo_12/y12m_final_texture_focus/weights/best.pt")
DEFAULT_RESNET = str(BASE_DIR / "app/resultadosRN/resnet50_finetune_best.pth")
DEFAULT_CONF = 0.10
DEFAULT_IOU = 0.50
DEFAULT_RESNET_FACTOR = 1.05     # ResNet wins if its confidence beats YOLO * factor
NODATA = 255                     # background value in the classification raster

RASTER_EXTS = "*.tif *.tiff *.img *.png *.jpg *.jpeg *.vrt *.jp2"


def species_label(class_id: int) -> str:
    """Species name for a class_id, including the NAO_IDENTIFICAVEL_ID
    sentinel. Shared by the review list, the comparison view and the
    exporter so the three never drift apart on how -1 is labelled."""
    if class_id == NAO_IDENTIFICAVEL_ID:
        return NAO_IDENTIFICAVEL_LABEL
    if 0 <= class_id < len(CLASSES):
        return CLASSES[class_id]
    return "?"
