# -*- coding: utf-8 -*-
"""Raster IO helpers: metadata reading, tile iteration, and band -> uint8 RGB
conversion. Pure (no Qt); rasterio is imported lazily so the app still runs
without it (falling back to Pillow for plain images)."""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np
from PIL import Image

from app.models.detection import RasterInfo


def read_metadata(path: str) -> RasterInfo:
    """Open a raster just to read its grid, CRS and transform."""
    if True:
        try:
            import rasterio
            with rasterio.open(path) as src:
                return RasterInfo(
                    width=src.width, height=src.height, count=src.count,
                    transform=src.transform, crs=src.crs,
                    georeferenced=src.crs is not None)
        except Exception as e:
            info = RasterInfo(error=str(e))
            # still try to report dimensions via Pillow
            try:
                with Image.open(path) as im:
                    info.width, info.height = im.size
            except Exception:
                pass
            return info
    # no rasterio -> plain image, pixel space only
    try:
        with Image.open(path) as im:
            w, h = im.size
        return RasterInfo(width=w, height=h, count=len(im.getbands()),
                          georeferenced=False)
    except Exception as e:
        return RasterInfo(error=str(e))


def iter_tiles(width: int, height: int, tile: int, overlap: int
               ) -> Iterator[Tuple[int, int, int, int, int]]:
    """Yield (index, col_off, row_off, w, h) covering the raster."""
    step = max(1, tile - overlap)
    idx = 0
    for r in range(0, height, step):
        for c in range(0, width, step):
            w = min(tile, width - c)
            h = min(tile, height - r)
            yield idx, c, r, w, h
            idx += 1


def to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """(bands, h, w) -> (h, w, 3) uint8, with a 2-98 percentile stretch for
    non-8-bit data."""
    bands = arr.shape[0]
    rgb = arr[:3] if bands >= 3 else np.repeat(arr[:1], 3, axis=0)
    rgb = np.transpose(rgb, (1, 2, 0))

    if rgb.dtype == np.uint8:
        return np.ascontiguousarray(rgb)

    out = np.zeros(rgb.shape, dtype=np.uint8)
    for c in range(3):
        ch = rgb[..., c].astype(np.float32)
        finite = ch[np.isfinite(ch)]
        if finite.size == 0:
            continue
        lo, hi = np.percentile(finite, (2, 98))
        if hi <= lo:
            lo, hi = float(finite.min()), float(finite.max() or 1.0)
        out[..., c] = np.clip((ch - lo) / max(hi - lo, 1e-6) * 255.0,
                              0, 255).astype(np.uint8)
    return out
