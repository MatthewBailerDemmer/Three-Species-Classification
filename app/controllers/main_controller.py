# -*- coding: utf-8 -*-
"""Main controller: owns the application state and the QSettings, connects the
view's intent signals to actions, launches the threaded services, and pushes
results back into the view. This is the only place that knows about all three
layers at once."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QThread, QSettings, Qt
from PySide6.QtWidgets import QApplication

from app.config import (TILE_DEFAULT, OVERLAP_DEFAULT,
                        DEFAULT_YOLO, DEFAULT_RESNET, DEFAULT_CONF, DEFAULT_IOU,
                        DEFAULT_RESNET_FACTOR)
from app.models.detection import AppState, TileResult
from app.models.ground_truth import (AmbiguousSpeciesColumnError, check_sidecars,
                                     load_ground_truth)
from app.models.pipeline import Pipeline
from app.models.raster import read_metadata
from app.services.inference_worker import InferenceWorker
from app.services.export_worker import ExportWorker
from app.views.main_window import MainWindow
from app.views.settings_dialog import SettingsDialog


class MainController(QObject):
    def __init__(self, window: MainWindow):
        super().__init__()
        self.window = window
        self.state = AppState()
        self.settings = QSettings("TreeSpecies", "ArcGISClassifier")

        self._inf_thread = None
        self._inf_worker = None
        self._exp_thread = None
        self._exp_worker = None

        self._connect()

    def _connect(self):
        self.window.openRequested.connect(self.open_raster)
        self.window.settingsRequested.connect(self.open_settings)
        self.window.runRequested.connect(self.run_pipeline)
        self.window.exportRequested.connect(self.export)
        self.window.gtRequested.connect(self.select_ground_truth)

    # ---------------------------------------------------------- open ----
    def open_raster(self):
        path = self.window.ask_open_path()
        if not path:
            return
        self.state.raster_path = path
        info = read_metadata(path)
        self.state.transform = info.transform
        self.state.crs = info.crs
        self.state.raster_size = info.size

        self.window.set_file(path)
        self.window.set_info(self._describe(info))
        self.window.carousel.set_orto(Path(path).stem)
        self.window.enable_run(True)
        self.window.enable_export(False)
        self._clear_results()

    def _describe(self, info) -> str:
        if info.error and not info.width:
            return f"Erro ao abrir imagem: {info.error}"
        tile = int(self.settings.value("tile", TILE_DEFAULT))
        ntx = -(-info.width // tile) if info.width else 0
        nty = -(-info.height // tile) if info.height else 0
        if info.georeferenced:
            crs_txt = info.crs.to_string() if info.crs else "sem CRS"
            return (f"Dimensões: {info.width} × {info.height} px  ·  "
                    f"{info.count} banda(s)  ·  CRS: {crs_txt}  ·  "
                    f"tiles {tile}px ≈ {ntx} × {nty} = {ntx * nty}")
        return (f"Dimensões: {info.width} × {info.height} px  ·  "
                f"sem georreferência → shapefiles sairão em coordenadas de pixel.")

    # ------------------------------------------------------ settings ----
    def open_settings(self):
        dlg = SettingsDialog(self.window, self.settings)
        if dlg.exec() == SettingsDialog.Accepted:
            dlg.save()
            if self.state.raster_path:
                self.window.set_info(self._describe(read_metadata(self.state.raster_path)))

    # --------------------------------------------------- ground truth ---
    def select_ground_truth(self):
        path = self.window.ask_gt_path()
        if not path:
            return

        epsg_override = None
        if path.lower().endswith(".shp"):
            sidecars = check_sidecars(path)
            if sidecars["missing_required"]:
                self.window.error(
                    "Shapefile incompleto",
                    "Faltam arquivo(s) obrigatório(s): "
                    + ", ".join(sidecars["missing_required"]))
                return
            if sidecars["missing_prj"]:
                epsg_override = self.window.ask_epsg()
                if not epsg_override:
                    return
            if sidecars["missing_cpg"]:
                self.window.warn(
                    "Sem .cpg",
                    "O shapefile não tem .cpg (encoding desconhecido). Se ele foi "
                    "gravado no ArcGIS em Latin-1, nomes acentuados podem vir "
                    "corrompidos.")

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            col_classe = None
            while True:
                try:
                    result = load_ground_truth(
                        path, self.state.crs, col_classe=col_classe,
                        epsg_override=epsg_override)
                    break
                except AmbiguousSpeciesColumnError as e:
                    QApplication.restoreOverrideCursor()
                    col_classe = self.window.ask_species_column(e.columns)
                    if not col_classe:
                        return
                    QApplication.setOverrideCursor(Qt.WaitCursor)
        except Exception as e:
            self.window.error("Erro ao ler ground truth", str(e))
            return
        finally:
            QApplication.restoreOverrideCursor()

        if result.pct_invalid > 0.5:
            self.window.warn(
                "Coluna de classe suspeita",
                f"{result.pct_invalid:.0%} das feições não têm um número de "
                f"classe reconhecível na coluna '{result.col_classe}' (regra: "
                "extrai o primeiro número do valor). Pode ser que a coluna "
                "guarde só o nome da espécie sem índice numérico.")

        self.state.gt_gdf = result.gdf
        self.state.gt_path = path
        self.window.set_gt_info(f"Ground truth: {Path(path).name} — "
                                f"{len(result.gdf)} copas anotadas")
        self.window.carousel.set_ground_truth(result.gdf, self.state.transform)

    # ----------------------------------------------------- pipeline -----
    def run_pipeline(self):

        self._clear_results()
        s = self.settings
        pipeline = Pipeline(
            s.value("yolo_path", DEFAULT_YOLO),
            s.value("resnet_path", DEFAULT_RESNET),
            s.value("device", "auto"))

        self._inf_worker = InferenceWorker(
            self.state.raster_path, pipeline,
            int(s.value("tile", TILE_DEFAULT)),
            int(s.value("overlap", OVERLAP_DEFAULT)),
            float(s.value("conf", DEFAULT_CONF)),
            float(s.value("iou", DEFAULT_IOU)),
            float(s.value("resnet_factor", DEFAULT_RESNET_FACTOR)))
        self._inf_thread = QThread()
        self._inf_worker.moveToThread(self._inf_thread)
        self._inf_thread.started.connect(self._inf_worker.run)
        self._inf_worker.progress.connect(self._on_progress)
        self._inf_worker.tile_ready.connect(self._on_tile)
        self._inf_worker.finished.connect(self._on_finished)
        self._inf_worker.failed.connect(self._on_failed)

        self.window.set_busy(True, True)
        self.window.progress_indeterminate()
        self.window.set_status("Carregando modelos e processando…")
        self._inf_thread.start()

    def _on_progress(self, done, total, msg):
        self.window.progress_set(done, total)
        self.window.set_status(msg)

    def _on_tile(self, tr: TileResult):
        self.state.results.append(tr)
        self.window.carousel.add_tile(tr, f"Tile {tr.index + 1}")

    def _on_finished(self, _total):
        self._stop_inf_thread()
        self.window.set_busy(False, True)
        self.window.progress_done()
        has = self.state.results != []
        self.window.enable_export(has)
        n = len(self.state.all_detections())
        self.window.set_status(
            f"Concluído: {len(self.state.results)} tiles, {n} copas detectadas.")

    def _on_failed(self, tb):
        self._stop_inf_thread()
        self.window.set_busy(False, self.state.raster_path is not None)
        self.window.progress_done()
        self.window.set_status("Falhou.")
        self.window.error("Erro no pipeline", tb)

    def _stop_inf_thread(self):
        if self._inf_thread:
            self._inf_thread.quit()
            self._inf_thread.wait()
            self._inf_thread = None
            self._inf_worker = None

    # ------------------------------------------------------- export -----
    def export(self):
        if not self.state.results:
            return

        want_mask = self.window.mask_checked()
        if self.state.transform is None or self.state.crs is None:
            self.window.warn(
                "Sem georreferência",
                "O raster não tem CRS/transform. Os shapefiles serão gerados em "
                "coordenadas de pixel, sem referência espacial no ArcGIS."
                + ("\n\nO raster de máscara (.tif) será ignorado, pois não teria "
                   "como alinhar sem georreferência." if want_mask else ""))
            want_mask = False

        start = str(Path(self.state.raster_path).parent) if self.state.raster_path else ""
        out_dir = self.window.ask_output_dir(start)
        if not out_dir:
            return

        dets = self.state.all_detections()
        if not dets:
            self.window.info("Nada a exportar", "Não há detecções revisadas para exportar.")
            return

        self._exp_worker = ExportWorker(
            dets, self.state.transform, self.state.crs, out_dir,
            gt_path=self.state.gt_path, gt_gdf=self.state.gt_gdf,
            driver=self.window.export_driver(),
            per_class=True, raster_size=self.state.raster_size,
            write_raster_mask=want_mask)
        self._exp_thread = QThread()
        self._exp_worker.moveToThread(self._exp_thread)
        self._exp_thread.started.connect(self._exp_worker.run)
        self._exp_worker.finished.connect(self._on_export_done)
        self._exp_worker.failed.connect(self._on_export_failed)

        self.window.enable_export(False)
        self.window.progress_indeterminate()
        self.window.set_status("Gerando shapefiles…")
        self._exp_thread.start()

    def _on_export_done(self, folder, mask_path):
        self._stop_exp_thread()
        self.window.enable_export(True)
        self.window.progress_done()
        self.window.set_status(f"Predições exportadas em: {folder}")
        mask_line = ("• tree_species_mask.tif — raster do tamanho/CRS/grade da "
                     "imagem original (valor do pixel = índice)\n") if mask_path else ""
        gt_line = ("• <orto>_ground_truth_<data_hora>.shp — cópia dos polígonos de "
                  "ground truth carregados, para comparar no ArcGIS/QGIS\n"
                  if self.state.gt_gdf is not None else "")
        self.window.info(
            "Concluído",
            "Predições revisadas exportadas — o ground truth original não foi tocado.\n\n"
            "• <orto>_predicoes_<data_hora>.shp — todas as predições, com "
            "pred_id, esp_pred, esp_final, cls_final, tocado etc.\n"
            "• NN_<Espécie>.shp — a mesma revisão, um arquivo por espécie\n"
            "• <orto>_comentarios_<data_hora>.csv — ID, espécie e comentário de cada copa\n"
            + gt_line + mask_line +
            "\nBasta soltar os arquivos na pasta e reabrir no ArcGIS/QGIS sobre o "
            "raster original. Simbolize o vetor por 'cls_final' (Categorias > "
            "Valores únicos) ou o raster pela tabela de valores.")

    def _on_export_failed(self, tb):
        self._stop_exp_thread()
        self.window.enable_export(True)
        self.window.progress_done()
        self.window.set_status("Falha ao exportar.")
        self.window.error("Erro ao exportar", tb)

    def _stop_exp_thread(self):
        if self._exp_thread:
            self._exp_thread.quit()
            self._exp_thread.wait()
            self._exp_thread = None
            self._exp_worker = None

    # -------------------------------------------------------- helpers ---
    def _clear_results(self):
        self.state.clear_results()
        self.window.carousel.clear()
