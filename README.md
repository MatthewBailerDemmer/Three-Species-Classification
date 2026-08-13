# Tree Species Classification over ArcGIS rasters

A PySide6 desktop app (MVC architecture) that runs a YOLOv12 + ResNet50
crown-classification pipeline on a georeferenced raster and exports the results
as ArcGIS shapefiles and an optional classification raster.

## What it does

1. **Choose an ArcGIS / ArcMap raster** — GeoTIFF, `.img`, `.tif`, `.jp2`, `.vrt`,
   or a plain image. ArcMap `.mxd` *project* files are not rasters; export the
   layer to GeoTIFF first (*Data → Export Data* or *Copy Raster*).
2. **Tiles it into 1024×1024** windows (read straight from disk via rasterio;
   tile size and overlap are configurable).
3. **Runs the pipeline** per tile: YOLOv12 detects crowns, ResNet50 classifies
   each crown, and ResNet's label wins only when its confidence beats YOLO's by
   the configured factor (1.05 by default).
4. **Carousel viewer** ("cartwheel") — annotated tiles with the 6-class legend,
   navigated with Previous/Next or the thumbnail filmstrip.
5. **Generates the masks** — georeferenced shapefiles (class index preserved in
   `class_id`) and, optionally, a full-extent classification GeoTIFF aligned to
   the original grid. Drop them beside the raster and reopen in ArcGIS.

## Architecture (MVC)

```
tree_species_arcgis/
├── main.py                        # entry point: builds View + Controller
├── requirements.txt
├── README.md
└── app/
    ├── config.py                  # constants, dependency probing, fonts (Qt-free)
    ├── models/                    # DOMAIN — pure, no Qt
    │   ├── detection.py           #   Detection, TileResult, RasterInfo, AppState
    │   ├── raster.py              #   metadata read, tiling, band→uint8 RGB
    │   ├── pipeline.py            #   YOLOv12 + ResNet50 inference
    │   └── exporter.py            #   shapefile + mask-raster writing
    ├── utils/
    │   └── rendering.py           #   PIL panel/legend drawing (Qt-free, used off-thread)
    ├── services/                  # THREADED WORKERS (QObject) bridging model↔view
    │   ├── inference_worker.py
    │   └── export_worker.py
    ├── views/                     # VIEW — dumb Qt widgets
    │   ├── main_window.py         #   chrome + intent signals + update methods
    │   ├── carousel.py            #   self-contained carousel widget
    │   ├── settings_dialog.py     #   model settings
    │   ├── image_utils.py         #   numpy RGB → QPixmap
    │   └── styles.py              #   stylesheet
    └── controllers/
        └── main_controller.py     # wires view signals → models/services, holds state
```

**Data flow.** The View emits intent signals (`openRequested`, `runRequested`,
`exportRequested`, …). The Controller owns `AppState` + `QSettings`, launches the
Services on `QThread`s, and calls the View's update methods with the results.
Models and `utils/rendering` never import Qt, so the heavy work runs safely off
the UI thread inside the Services. Swapping the UI, or driving the pipeline
head-less, means reusing `app/models` and `app/services` without touching Qt.

## Install & run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Prefer conda for the geospatial stack if pip fights GDAL:

```bash
conda install -c conda-forge pyside6 rasterio geopandas pytorch torchvision ultralytics
```

The window opens even if some packages are missing — it says which, and disables
only the affected step.

## Usage

1. **Modelo…** → point to your weights (defaults match the notebook), pick device
   and thresholds. Settings persist between launches.
2. **Abrir raster ArcGIS…** → pick the GeoTIFF.
3. **Dividir e classificar** → tiles stream into the carousel as they finish.
4. **Gerar shapefiles (máscaras)** (+ optionally tick *raster de máscara*) →
   choose a folder (defaults to the raster's own folder).

## Output & alignment

No image stitching is needed: detections are shifted to full-image pixel
coordinates and projected through the raster's affine transform + CRS, so the
outputs overlay the source in ArcGIS. Keep the shapefile sidecars together
(`.shp`, `.shx`, `.dbf`, `.prj`).

- `tree_species_all.shp` — every crown; fields `class_id`, `species`,
  `yolo_conf`, `res_conf`. Symbolize by **class_id**.
- `NN_<Species>.shp` — one file per species.
- `tree_species_mask.tif` *(optional)* — single-band classification raster with
  the **same width, height, CRS and grid as the original**; species index per
  pixel, `255` = nodata, with a colour table. Higher-confidence crowns win
  overlaps. (Requires a georeferenced raster.)

Geometry is a rectangle per detection (YOLO boxes); if your YOLO weights are a
segmentation model, crown polygons are used instead.

## Class indices (must match your training)

| id | species    | id | species   |
|----|------------|----|-----------|
| 0  | Sem folhas | 3  | Vassourão |
| 1  | Araucária  | 4  | Jacatirão |
| 2  | Palmeira   | 5  | Licurana  |
