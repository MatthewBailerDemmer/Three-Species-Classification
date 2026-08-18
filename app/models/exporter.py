# -*- coding: utf-8 -*-
"""Export logic (no Qt): turn reviewed detections into georeferenced
shapefiles/GeoPackages and an optional full-extent classification raster
aligned to the original image grid.

Detections arrive in GLOBAL (full-image) pixel coordinates; the raster's
affine transform + CRS project them into world coordinates, so no image
stitching is needed for the outputs to overlay the source in ArcGIS.

See HANDOFF_gui_revisao_deteccoes.md section 7 for the field list, the
ground-truth read-only guard, and the atomic-write requirement."""

from __future__ import annotations

import csv
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from app.config import CLASSES, CORES, NODATA, species_label
from app.models.detection import Detection

# All <= 10 chars: the shapefile DBF silently truncates longer names.
FIELD_NAMES = ["pred_id", "orto", "tile_id", "det_idx", "esp_pred", "esp_final",
              "cls_final", "conf_det", "esp_cls", "conf_cls", "tocado", "data_exp"]


class GroundTruthOverwriteError(Exception):
    """Raised when the chosen output directory is the ground truth's own
    directory -- refused even if the user insists in the dialog."""


class FieldNameTooLongError(Exception):
    """Raised instead of letting GDAL silently truncate a >10-char field."""


def detection_to_geom(det: Detection, transform):
    """Build a shapely polygon in world coordinates (or pixel space if
    transform is None). A plain multiplication by the affine transform on
    pixel-space coordinates is exactly the "ul corner" convention documented
    in app/models/raster.py (no center-of-pixel shift), so this stays
    consistent with pixel_to_world without needing to import rasterio here."""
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


def _validate_field_names():
    too_long = [f for f in FIELD_NAMES if len(f) > 10]
    if too_long:
        raise FieldNameTooLongError(
            f"Campo(s) acima de 10 caracteres (o DBF truncaria silenciosamente): {too_long}")


def _guard_against_gt_overwrite(out_dir: str, gt_path: Optional[str]):
    if not gt_path:
        return
    gt_dir = Path(gt_path).resolve().parent
    if Path(out_dir).resolve() == gt_dir:
        raise GroundTruthOverwriteError(
            "A pasta de saída escolhida é a mesma do shapefile de ground truth. "
            "Selecione outra pasta -- os arquivos de ground truth nunca são "
            "sobrescritos, mesmo que os nomes de arquivo sejam diferentes.")


def _detection_record(d: Detection, stamp: datetime) -> dict:
    has_resnet = 0 <= d.resnet_class_id < len(CLASSES)
    return {
        "pred_id": d.pred_id,
        "orto": d.orto,
        "tile_id": d.tile_id,
        "det_idx": int(d.det_idx),
        "esp_pred": species_label(d.pred_class_id),
        "esp_final": species_label(d.class_id),
        "cls_final": int(d.class_id),
        "conf_det": round(float(d.yolo_conf), 4),
        "esp_cls": species_label(d.resnet_class_id) if has_resnet else "",
        "conf_cls": round(float(d.resnet_conf), 4) if has_resnet else 0.0,
        "tocado": int(d.touched),
        "data_exp": stamp.isoformat(timespec="seconds"),
    }


def _write_comments_csv(detections: List[Detection], orto_stem: str,
                        stamp: datetime, tmp_dir: str) -> str:
    """ID + espécie + comentário, one row per detection -- separate from the
    shapefile's frozen field list (section 7.3), written alongside it.
    utf-8-sig so accented species names/comments open correctly in Excel."""
    name = f"{orto_stem}_comentarios_{stamp:%Y%m%d_%H%M}.csv"
    path = os.path.join(tmp_dir, name)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["pred_id", "especie", "comentario"])
        for d in detections:
            writer.writerow([d.pred_id, species_label(d.class_id), d.comment])
    return name


def write_shapefiles(detections: List[Detection], transform, crs, out_dir: str,
                     gt_path: Optional[str] = None, gt_gdf=None,
                     driver: str = "ESRI Shapefile",
                     per_class: bool = True) -> List[str]:
    """Writes the combined predictions file (and, if per_class, one file per
    species), plus -- when gt_gdf is given -- a copy of the ground truth
    polygons alongside them, all into out_dir. This is a NEW file, not a
    write to the original GT source, so it doesn't conflict with the
    read-only guard below (which still applies to `out_dir` itself: it can
    never be the GT's own directory). Returns the list of primary output
    paths (.shp or .gpkg, not the shapefile sidecars)."""
    import geopandas as gpd

    _validate_field_names()
    _guard_against_gt_overwrite(out_dir, gt_path)
    if not detections:
        return []

    os.makedirs(out_dir, exist_ok=True)
    crs_out = _crs_to_wkt(crs)
    stamp = datetime.now()
    orto_stem = detections[0].orto or "predicoes"
    ext = ".gpkg" if driver == "GPKG" else ".shp"
    is_shp = driver != "GPKG"

    records = [_detection_record(d, stamp) for d in detections]
    geoms = [detection_to_geom(d, transform) for d in detections]
    gdf = gpd.GeoDataFrame(records, geometry=geoms, crs=crs_out)

    if len(gdf) and not gdf.geometry.is_valid.all():
        raise ValueError("Geometria inválida gerada a partir das detecções -- "
                         "exportação abortada antes de gravar qualquer arquivo.")

    def _write_one(frame, path: str):
        if is_shp:
            frame.to_file(path, driver="ESRI Shapefile", encoding="utf-8")
            Path(path).with_suffix(".cpg").write_text("UTF-8", encoding="ascii")
        else:
            frame.to_file(path, driver="GPKG")

    # Write to a scratch dir first, move into out_dir only once everything
    # succeeded -- a half-written shapefile (.shp present, .dbf missing)
    # looks valid in a file browser and is worse than no file at all.
    tmp_dir = tempfile.mkdtemp(prefix="tsc_export_")
    try:
        main_name = f"{orto_stem}_predicoes_{stamp:%Y%m%d_%H%M}{ext}"
        _write_one(gdf, os.path.join(tmp_dir, main_name))
        primary_names = [main_name]

        csv_name = _write_comments_csv(detections, orto_stem, stamp, tmp_dir)
        primary_names.append(csv_name)

        if per_class:
            for cid in sorted(gdf["cls_final"].unique()):
                sub = gdf[gdf["cls_final"] == cid]
                if len(sub) == 0:
                    continue
                safe = species_label(cid).replace(" ", "_")
                for accent, plain in (("á", "a"), ("ã", "a"), ("ç", "c")):
                    safe = safe.replace(accent, plain)
                cid_tag = f"{cid:02d}" if cid >= 0 else "na"
                name = f"{cid_tag}_{safe}{ext}"
                _write_one(sub, os.path.join(tmp_dir, name))
                primary_names.append(name)

        if gt_gdf is not None and len(gt_gdf):
            gt_out = gt_gdf[["cls", "geometry"]].copy()
            gt_out["especie"] = gt_out["cls"].apply(species_label)
            gt_out["orto"] = orto_stem
            if gt_out.crs != crs_out:
                gt_out = gt_out.set_crs(crs_out, allow_override=True)
            gt_name = f"{orto_stem}_ground_truth_{stamp:%Y%m%d_%H%M}{ext}"
            _write_one(gt_out, os.path.join(tmp_dir, gt_name))
            primary_names.append(gt_name)

        written = []
        for p in Path(tmp_dir).iterdir():
            dest = Path(out_dir) / p.name
            shutil.move(str(p), str(dest))
            written.append(str(dest))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    primary_set = set(primary_names)
    return [w for w in written if Path(w).name in primary_set]


def write_mask_raster(detections: List[Detection], transform, crs,
                      raster_size, out_dir: str) -> Optional[str]:
    """Burn detections onto a single-band raster with the exact size, CRS and
    grid of the original image, so it overlays pixel-for-pixel. Returns the
    path or None when it cannot be produced (missing rasterio / georeferencing)."""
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
               int(detections[i].class_id)) for i in order
              if detections[i].class_id >= 0]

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
