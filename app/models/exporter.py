# -*- coding: utf-8 -*-
"""Export logic (no Qt): turn detections into georeferenced shapefiles and an
optional full-extent classification raster aligned to the original image grid.

Detections arrive in GLOBAL (full-image) pixel coordinates; the raster's affine
transform + CRS project them into world coordinates, so no image stitching is
needed for the outputs to overlay the source in ArcGIS."""

from __future__ import annotations

import os
from typing import List, Optional

from app.config import CLASSES, CORES, NODATA
from app.models.detection import Detection


def detection_to_geom(det: Detection, transform):
    """Build a shapely polygon in world coordinates (or pixel space if
    transform is None)."""
    from shapely.geometry import Polygon
    if det.polygon and len(det.polygon) >= 3:
        ring = det.polygon
    else:
        ring = [(det.x1, det.y1), (det.x2, det.y1),
                (det.x2, det.y2), (det.x1, det.y2)]
    if transform is not None:
        ring = [tuple(transform * (px, py)) for px, py in ring]
    return Polygon(ring)


def _crs_to_wkt(crs) -> Optional[str]:
    if crs is None:
        return None
    try:
        return crs.to_wkt()
    except Exception:
        return str(crs)


def write_shapefiles(detections: List[Detection], transform, crs,
                     out_dir: str, per_class: bool = True) -> List[str]:
    """Write a combined shapefile and (optionally) one per species. Returns the
    list of .shp paths written."""
    import geopandas as gpd

    os.makedirs(out_dir, exist_ok=True)
    crs_out = _crs_to_wkt(crs)

    records, geoms = [], []
    for d in detections:
        geoms.append(detection_to_geom(d, transform))
        records.append({
            "class_id": int(d.class_id),           # index preserved for ArcGIS
            "species": CLASSES[d.class_id],
            "yolo_conf": round(float(d.yolo_conf), 4),
            "res_conf": round(float(d.resnet_conf), 4),
        })

    gdf = gpd.GeoDataFrame(records, geometry=geoms, crs=crs_out)

    paths = [os.path.join(out_dir, "tree_species_all.shp")]
    gdf.to_file(paths[0])

    if per_class:
        for cid, name in enumerate(CLASSES):
            sub = gdf[gdf["class_id"] == cid]
            if len(sub) == 0:
                continue
            safe = name.replace(" ", "_").replace("á", "a").replace("ç", "c")
            p = os.path.join(out_dir, f"{cid:02d}_{safe}.shp")
            sub.to_file(p)
            paths.append(p)
    return paths


def write_mask_raster(detections: List[Detection], transform, crs,
                      raster_size, out_dir: str) -> Optional[str]:
    """Burn detections onto a single-band raster with the exact size, CRS and
    grid of the original image, so it overlays pixel-for-pixel. Returns the path
    or None when it cannot be produced (missing rasterio / georeferencing)."""
    if transform is None or crs is None or not raster_size:
        return None
    import rasterio
    from rasterio.features import rasterize

    W, H = raster_size
    # Draw lower-confidence crowns first so higher-confidence ones win overlaps.
    order = sorted(range(len(detections)),
                   key=lambda i: max(detections[i].yolo_conf,
                                     detections[i].resnet_conf))
    shapes = [(detection_to_geom(detections[i], transform),
               int(detections[i].class_id)) for i in order]

    mask = rasterize(shapes, out_shape=(H, W), transform=transform,
                     fill=NODATA, dtype="uint8", all_touched=False)

    profile = {
        "driver": "GTiff", "height": H, "width": W, "count": 1,
        "dtype": "uint8", "crs": crs, "transform": transform,
        "nodata": NODATA, "compress": "lzw", "tiled": True,
    }
    out = os.path.join(out_dir, "tree_species_mask.tif")
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(mask, 1)
        dst.write_colormap(1, {i: CORES[i] for i in CORES})  # species colours
    return out
