# -*- coding: utf-8 -*-
"""Ground-truth shapefile handling: sidecar validation, species-column
detection, the notebook's class remapping (drops Cedro, shifts indices), and
world<->tile-pixel conversion for display. Pure (no Qt) -- raises typed
exceptions so the view layer decides which dialog to show.

See HANDOFF_gui_revisao_deteccoes.md sections 2.3, 4.2, 4.3, 4.4."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.models.raster import world_to_pixel

REQUIRED_EXTS = [".shp", ".shx", ".dbf"]
CRITICAL_EXT = ".prj"
OPTIONAL_EXT = ".cpg"

CANDIDATE_COLUMNS = ["classe", "class", "species", "especie", "label", "tipo"]
CEDRO_CLASS = 3                  # removed by the notebook; classes above it shift down by 1


class AmbiguousSpeciesColumnError(Exception):
    """No column name matched CANDIDATE_COLUMNS; the caller must ask the
    user to pick one from `columns`."""
    def __init__(self, columns: List[str]):
        self.columns = columns
        super().__init__("Não foi possível identificar a coluna de espécie.")


# -- sidecar validation (section 4.2) ----------------------------------------

def check_sidecars(shp_path: str) -> Dict[str, object]:
    """Only meaningful for .shp; .gpkg is a single file with none of this.
    Returns {"missing_required": [...], "missing_prj": bool, "missing_cpg": bool}."""
    p = Path(shp_path)
    missing_required = [ext for ext in REQUIRED_EXTS if not p.with_suffix(ext).exists()]
    return {
        "missing_required": missing_required,
        "missing_prj": not p.with_suffix(CRITICAL_EXT).exists(),
        "missing_cpg": not p.with_suffix(OPTIONAL_EXT).exists(),
    }


# -- column detection + class remap (section 2.3 / 4.3) ---------------------

def detect_species_column(columns) -> Optional[str]:
    lower = {str(c).lower(): c for c in columns}
    for cand in CANDIDATE_COLUMNS:
        if cand in lower:
            return lower[cand]
    return None


def extract_class_numbers(series):
    """Literal port of the notebook's number extraction: only digits from
    the column's string form survive; unparseable values become -1."""
    return (
        series.astype(str)
        .str.extract(r"(\d+)")[0]
        .astype(float)
        .fillna(-1)
        .astype(int)
    )


def remap_classes(gdf, col_classe: str):
    """`gdf[col_classe]` must already hold extracted integers (see
    extract_class_numbers). Drops Cedro (class 3) and shifts classes above it
    down by one, matching the notebook's original 7-class dataset -> the
    app's 6 classes. Returns gdf[["cls", "geometry"]]."""
    gdf = gdf[gdf[col_classe] != CEDRO_CLASS].copy()
    gdf.loc[gdf[col_classe] > CEDRO_CLASS, col_classe] -= 1
    gdf["cls"] = gdf[col_classe].astype(int)
    return gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty][["cls", "geometry"]]


@dataclass
class GroundTruthLoadResult:
    gdf: object                  # GeoDataFrame[cls, geometry]
    col_classe: str
    pct_invalid: float           # fraction of rows whose class number was unparseable (-1)


def load_ground_truth(shp_path: str, crs_alvo, col_classe: Optional[str] = None,
                      epsg_override: Optional[int] = None) -> GroundTruthLoadResult:
    """Read + reproject + remap. Reprojects the VECTOR to the raster's CRS,
    never the other way (resampling the raster would degrade the pixels the
    model was trained on -- section 4.3)."""
    import geopandas as gpd

    gdf = gpd.read_file(shp_path)

    if gdf.crs is None and epsg_override:
        gdf = gdf.set_crs(epsg=epsg_override)
    if crs_alvo is not None and gdf.crs != crs_alvo:
        gdf = gdf.to_crs(crs_alvo)

    if col_classe is None:
        col_classe = detect_species_column(gdf.columns)
        if col_classe is None:
            raise AmbiguousSpeciesColumnError(list(gdf.columns))

    gdf[col_classe] = extract_class_numbers(gdf[col_classe])
    pct_invalid = float((gdf[col_classe] == -1).mean()) if len(gdf) else 0.0

    result_gdf = remap_classes(gdf, col_classe)
    return GroundTruthLoadResult(result_gdf, col_classe, pct_invalid)


# -- tile geometry + display conversion (sections 2.5, 4.4, 4.5) ------------

def tile_polygon(transform, row_off: int, col_off: int, tile: int):
    """The same tile_poly the notebook builds per-tile in section 2.5, used
    both there (for training-set assignment via centroid) and here (for
    display, via intersects -- see select_gt_for_tile)."""
    from shapely.geometry import box
    from app.models.raster import pixel_to_world

    x_ul, y_ul = pixel_to_world(transform, row_off, col_off)
    x_lr, y_lr = pixel_to_world(transform, row_off + tile, col_off + tile)
    return box(x_ul, y_lr, x_lr, y_ul)


def select_gt_for_tile(gdf, tile_poly):
    """Uses `intersects`, NOT `within` (which is what the notebook uses to
    assign each crown to exactly one training tile). For DISPLAY, `within`
    would make a crown straddling two tiles vanish from the one that isn't
    its centroid's tile, and the user would wrongly conclude it was never
    annotated. Do not "fix" this back to `within` -- see section 4.4."""
    if gdf is None or len(gdf) == 0:
        return gdf
    return gdf[gdf.geometry.intersects(tile_poly)]


def _polygon_rings(geom) -> List[List[Tuple[float, float]]]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [list(geom.exterior.coords)]
    if geom.geom_type == "MultiPolygon":
        return [list(part.exterior.coords) for part in geom.geoms]
    return []


def gt_geom_to_local_px(geom, transform, col_off: int, row_off: int
                        ) -> List[List[Tuple[float, float]]]:
    """World-coordinate GT geometry -> tile-local pixel rings, via the
    single world<->pixel convention in raster.py (section 4.5). Returns one
    ring per polygon part (plain Polygon -> one ring; MultiPolygon -> one
    per part)."""
    rings = []
    for ring in _polygon_rings(geom):
        local = []
        for x, y in ring:
            row, col = world_to_pixel(transform, x, y)
            local.append((col - col_off, row - row_off))
        rings.append(local)
    return rings
