# -*- coding: utf-8 -*-
"""Application-wide configuration: domain constants, optional-dependency
probing, and font resolution. This module has NO Qt dependency so it can be
imported from every layer (models, services, views)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from PIL import ImageFont

# --------------------------------------------------------------- domain -----

TILE_DEFAULT = 1024

CLASSES = ["Sem folhas", "Araucária", "Palmeira", "Vassourão", "Jacatirão", "Licurana"]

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





# ------------------------------------------------------------------ fonts ---

def _resolve_font_path() -> Optional[str]:
    try:
        import matplotlib
        p = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
        if os.path.exists(p):
            return p
    except Exception:
        pass
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if os.path.exists(candidate):
            return candidate
    return None


_FONT_PATH = _resolve_font_path()


def pil_font(size: int) -> ImageFont.FreeTypeFont:
    if _FONT_PATH:
        try:
            return ImageFont.truetype(_FONT_PATH, size)
        except Exception:
            pass
    return ImageFont.load_default()


FONT_TITLE = pil_font(38)
FONT_LEGEND = pil_font(26)
FONT_ITEM = pil_font(24)
FONT_LABEL = pil_font(22)
