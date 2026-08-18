# -*- coding: utf-8 -*-
"""Raster IO helpers: metadata reading, tile iteration, band normalization,
and the pixel<->world coordinate convention. Pure (no Qt); rasterio is
imported lazily so the app still runs without it (falling back to Pillow for
plain images)."""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np
from PIL import Image

from app.models.detection import RasterInfo


def read_metadata(path: str) -> RasterInfo:
    """Open a raster just to read its grid, CRS and transform."""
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


def iter_tiles(width: int, height: int, tile: int, overlap: int
               ) -> Iterator[Tuple[int, int, int, int, int]]:
    """Yield (index, col_off, row_off, tile, tile) covering the raster.

    Partial tiles at the bottom/right border are SKIPPED entirely (not
    shrunk), matching the notebook's `if y+TILE_SIZE>H or x+TILE_SIZE>W:
    continue` -- see HANDOFF_gui_revisao_deteccoes.md section 2.5/3."""
    step = max(1, tile - overlap)
    idx = 0
    for r in range(0, height, step):
        for c in range(0, width, step):
            if r + tile > height or c + tile > width:
                continue
            yield idx, c, r, tile, tile
            idx += 1


def normalizar_tile(img: np.ndarray) -> np.ndarray:
    """(bands, h, w) -> (h, w, 3) uint8. Literal port of the notebook's
    `normalizar_tile`: percentile 1.5-99.2 stretch per band, computed only
    over pixels > 0, AFTER dividing by the tile's own global max. This is
    the exact radiometry the YOLO weights were trained on -- do not replace
    with an "equivalent" stretch (e.g. plain min/max or a different
    percentile pair): the pixels come out different and detection quality
    degrades silently. See HANDOFF_gui_revisao_deteccoes.md section 2.2."""
    img = img.astype(np.float32)

    if np.max(img) <= 0 or np.mean(img > 0) < 0.1:
        return np.moveaxis(img, 0, -1).astype(np.uint8)

    img_norm = img / np.max(img)

    for i in range(img_norm.shape[0]):
        banda = img_norm[i]
        validos = banda[banda > 0]

        if validos.size == 0:
            continue

        lo, hi = np.percentile(validos, (1.5, 99.2))
        banda = np.clip((banda - lo) / (hi - lo + 1e-6), 0, 1)
        img_norm[i] = banda

    rgb = np.moveaxis(img_norm, 0, -1)
    return (rgb * 255).astype(np.uint8)


def pixel_to_world(transform, row: float, col: float) -> Tuple[float, float]:
    """Global-raster pixel -> world coordinate, upper-left pixel corner (not
    the center). See section 4.5: rasterio.transform.xy defaults to
    "center", which offsets bbox corners by half a pixel."""
    import rasterio.transform
    return rasterio.transform.xy(transform, row, col, offset="ul")


def world_to_pixel(transform, x: float, y: float) -> Tuple[float, float]:
    """World coordinate -> global-raster pixel (row, col), the inverse of
    pixel_to_world's "ul" convention."""
    import rasterio.transform
    return rasterio.transform.rowcol(transform, x, y)
