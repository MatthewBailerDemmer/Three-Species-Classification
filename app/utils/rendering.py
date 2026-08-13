# -*- coding: utf-8 -*-
"""Headless rendering (PIL/numpy only, no Qt) of the annotated prediction tiles,
the legend, and the composed carousel panels. Kept Qt-free so it can run inside
the background inference worker."""

from __future__ import annotations

from typing import List

import numpy as np
from PIL import Image, ImageDraw

from app.config import (CLASSES, CORES, FONT_TITLE, FONT_LEGEND, FONT_ITEM,
                        FONT_LABEL)
from app.models.detection import Detection


def _draw_label(draw: ImageDraw.ImageDraw, x1: int, y1: int, w: int, h: int,
                text: str, colour):
    """Adaptive label placement that avoids running off the image edges."""
    left, top, right, bottom = draw.textbbox((0, 0), text, font=FONT_LABEL)
    tw, th = right - left, bottom - top
    pad_x, pad_y = 6, 4

    tx = x1 + 6
    ty = y1 - (th + pad_y * 2 + 4)
    if ty < 0:                                   # no room above -> inside top
        ty = y1 + 4
    if tx + tw + pad_x * 2 > w:                  # clamp right edge
        tx = w - (tw + pad_x * 2) - 2
    tx = max(2, tx)
    if ty + th + pad_y * 2 > h:                  # clamp bottom edge
        ty = h - th - pad_y * 2 - 2
    ty = max(0, ty)

    draw.rectangle((tx - pad_x, ty - pad_y, tx + tw + pad_x, ty + th + pad_y),
                   fill=(0, 0, 0))
    draw.text((tx, ty - top), text, font=FONT_LABEL, fill=colour)


def render_prediction(tile_rgb: np.ndarray, dets: List[Detection]) -> Image.Image:
    im = Image.fromarray(np.ascontiguousarray(tile_rgb)).convert("RGB")
    draw = ImageDraw.Draw(im)
    w, h = im.size
    for d in dets:
        colour = CORES.get(d.class_id, (255, 255, 255))
        if d.polygon and len(d.polygon) >= 3:
            draw.line(d.polygon + [d.polygon[0]], fill=colour, width=3)
        else:
            draw.rectangle((d.x1, d.y1, d.x2, d.y2), outline=colour, width=3)
        text = f"{d.class_id} {CLASSES[d.class_id]}  Y:{d.yolo_conf:.2f} R:{d.resnet_conf:.2f}"
        _draw_label(draw, int(d.x1), int(d.y1), w, h, text, colour)
    return im


def build_legend(height: int, width: int = 320) -> Image.Image:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 12), "Legenda", font=FONT_LEGEND, fill=(0, 0, 0))
    y = 62
    for i, name in enumerate(CLASSES):
        draw.rectangle((20, y, 52, y + 28), fill=CORES[i], outline=(0, 0, 0))
        draw.text((66, y - 1), f"{i} - {name}", font=FONT_ITEM, fill=(0, 0, 0))
        y += 42
    return img


def build_panel(tile_rgb: np.ndarray, dets: List[Detection], index: int,
                total: int, col_off: int, row_off: int) -> np.ndarray:
    pred = render_prediction(tile_rgb, dets)
    pw, ph = pred.size
    legend_w = 320
    m_l, m_r, m_top, m_bot, gap = 40, 40, 90, 40, 30

    panel = Image.new("RGB", (m_l + pw + gap + legend_w + m_r, m_top + ph + m_bot),
                      (255, 255, 255))
    draw = ImageDraw.Draw(panel)

    subtitle = (f"Tile {index + 1}/{total}   ·   origem px ({col_off}, {row_off})"
                f"   ·   {len(dets)} copas")
    draw.text((m_l, 30), "Predições YOLOv12 + ResNet50", font=FONT_TITLE, fill=(0, 0, 0))
    draw.text((m_l, 74), subtitle, font=FONT_ITEM, fill=(90, 90, 90))

    panel.paste(pred, (m_l, m_top))
    panel.paste(build_legend(ph, legend_w), (m_l + pw + gap, m_top))
    return np.asarray(panel)
