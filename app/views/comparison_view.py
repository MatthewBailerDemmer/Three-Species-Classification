# -*- coding: utf-8 -*-
"""Two synced matplotlib panels: ground truth (left) vs predictions (right),
sharing one background tile image, zoom and pan -- never drawn on the same
axes. See HANDOFF_gui_revisao_deteccoes.md section 4.6.

sharex=True/sharey=True on creation is what keeps zoom/pan locked between the
two panels (matplotlib propagates view-limit changes within a shared-axes
group automatically); the NavigationToolbar gives the user the zoom/pan tools
that trigger it.

Also owns the two interactive editing modes on the predictions panel only
(ground truth stays read-only, per the project's hard rule): dragging a
corner resizes a box, dragging its interior moves it, and "add" mode lets the
reviewer drag out a brand-new box to hand-classify."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Polygon as MplPolygon, Rectangle
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget
from PySide6.QtCore import Signal

from app.config import CORES, CLASSES, NAO_IDENTIFICAVEL_ID, NAO_IDENTIFICAVEL_LABEL
from app.models.detection import Detection

_NAO_IDENT_COLOR = (150, 150, 150)
_MIN_BOX_SIZE = 2.0     # px, in tile-local coordinates -- ignore accidental clicks


def _rgb01(class_id: int) -> Tuple[float, float, float]:
    r, g, b = CORES.get(class_id, _NAO_IDENT_COLOR)
    return (r / 255.0, g / 255.0, b / 255.0)


class ComparisonView(QWidget):
    NO_GT_LOADED_MSG = "Nenhum shapefile de ground truth carregado."
    EMPTY_GT_MSG = "Sem anotação nesta área."

    # (x1, y1, x2, y2) of a newly drawn box, tile-local pixel coords.
    boxDrawn = Signal(float, float, float, float)
    # An existing detection's geometry was moved/resized (mutated in place).
    geometryChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(16, 8))
        self.ax_gt, self.ax_pred = self.figure.subplots(
            1, 2, sharex=True, sharey=True)
        self.figure.subplots_adjust(bottom=0.1, wspace=0.04)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(700, 500)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)

        self._edit_mode = False
        self._add_mode = False
        self._pred_items: List[dict] = []     # rectangle-editable preds only
        self._drag = None                      # active move/resize state
        self._new_box = None                   # [x1, y1, x2, y2] while drawing
        self._new_box_patch = None
        self._col_off = 0
        self._row_off = 0

        self.btn_edit = QPushButton("✏  Editar caixas")
        self.btn_edit.setCheckable(True)
        self.btn_edit.setToolTip(
            "Arraste um canto para redimensionar, ou o interior para mover.")
        self.btn_edit.toggled.connect(self._on_edit_toggled)
        self.btn_add = QPushButton("＋  Nova detecção")
        self.btn_add.setCheckable(True)
        self.btn_add.setToolTip("Arraste no painel de predições para desenhar uma caixa nova.")
        self.btn_add.toggled.connect(self._on_add_toggled)

        tools_row = QHBoxLayout()
        tools_row.addWidget(self.toolbar)
        tools_row.addStretch(1)
        tools_row.addWidget(self.btn_edit)
        tools_row.addWidget(self.btn_add)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(tools_row)
        layout.addWidget(self.canvas, 1)

        self._build_legend()
        self.clear()

    def _build_legend(self):
        handles = [Patch(facecolor="none", edgecolor=_rgb01(i), label=f"{i} - {name}")
                  for i, name in enumerate(CLASSES)]
        handles.append(Patch(facecolor="none", edgecolor=_rgb01(NAO_IDENTIFICAVEL_ID),
                             label=NAO_IDENTIFICAVEL_LABEL))
        self.figure.legend(handles=handles, loc="lower center", ncol=4, fontsize=8,
                           frameon=False)

    # -- editing mode toggles --------------------------------------------
    def _on_edit_toggled(self, checked: bool):
        if checked:
            self.btn_add.setChecked(False)
        self._edit_mode = checked
        self._sync_toolbar_enabled()

    def _on_add_toggled(self, checked: bool):
        if checked:
            self.btn_edit.setChecked(False)
        self._add_mode = checked
        self._sync_toolbar_enabled()

    def _sync_toolbar_enabled(self):
        # Box dragging and the toolbar's own pan/zoom drag both want the
        # mouse -- keep them from fighting over it instead of reconciling
        # gestures.
        self.toolbar.setEnabled(not (self._edit_mode or self._add_mode))

    # -- zoom ----------------------------------------------------------
    def _on_scroll(self, event):
        """The toolbar only gives click-drag rectangle zoom; scrolling does
        nothing by default in matplotlib, which reads as "zoom is broken"
        for anyone used to a GIS viewer. Wire the wheel up too, zooming
        around the cursor. Because ax_gt/ax_pred share x/y (see __init__),
        rescaling one via set_xlim/set_ylim propagates to the other through
        matplotlib's shared-axes group -- no manual sync needed."""
        ax = event.inaxes
        if ax is None or event.xdata is None or event.ydata is None:
            return
        scale = 1 / 1.25 if event.button == "up" else 1.25
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        xdata, ydata = event.xdata, event.ydata

        relx = (xdata - xlim[0]) / (xlim[1] - xlim[0])
        rely = (ydata - ylim[0]) / (ylim[1] - ylim[0])
        new_w = (xlim[1] - xlim[0]) * scale
        new_h = (ylim[1] - ylim[0]) * scale

        ax.set_xlim(xdata - new_w * relx, xdata + new_w * (1 - relx))
        ax.set_ylim(ydata - new_h * rely, ydata + new_h * (1 - rely))
        self.canvas.draw_idle()

    # -- box editing / creation ------------------------------------------
    def _pixel_tolerance(self, px: float = 8.0) -> float:
        inv = self.ax_pred.transData.inverted()
        x0, _ = inv.transform((0, 0))
        x1, _ = inv.transform((px, 0))
        return abs(x1 - x0)

    def _hit_test(self, x: float, y: float, tol: float) -> Optional[Tuple[dict, str]]:
        for item in self._pred_items:
            patch = item["patch"]
            x1, y1 = patch.get_x(), patch.get_y()
            x2, y2 = x1 + patch.get_width(), y1 + patch.get_height()
            for name, (cx, cy) in (("tl", (x1, y1)), ("tr", (x2, y1)),
                                   ("bl", (x1, y2)), ("br", (x2, y2))):
                if abs(x - cx) <= tol and abs(y - cy) <= tol:
                    return item, name
            if x1 - tol <= x <= x2 + tol and y1 - tol <= y <= y2 + tol:
                return item, "move"
        return None

    def _on_press(self, event):
        if event.inaxes is not self.ax_pred or event.button != 1:
            return

        if self._add_mode:
            self._new_box = [event.xdata, event.ydata, event.xdata, event.ydata]
            self._new_box_patch = Rectangle(
                (event.xdata, event.ydata), 0, 0, fill=False,
                edgecolor="white", linewidth=1.5, linestyle=":")
            self.ax_pred.add_patch(self._new_box_patch)
            self.canvas.draw_idle()
            return

        if not self._edit_mode:
            return
        hit = self._hit_test(event.xdata, event.ydata, self._pixel_tolerance())
        if hit is None:
            return
        item, corner = hit
        x1, y1 = item["patch"].get_x(), item["patch"].get_y()
        x2, y2 = x1 + item["patch"].get_width(), y1 + item["patch"].get_height()
        self._drag = {"item": item, "corner": corner,
                      "start": (event.xdata, event.ydata),
                      "orig": (x1, y1, x2, y2), "live": (x1, y1, x2, y2)}

    def _on_motion(self, event):
        if event.inaxes is not self.ax_pred or event.xdata is None:
            return

        if self._add_mode and self._new_box is not None:
            self._new_box[2], self._new_box[3] = event.xdata, event.ydata
            x1, y1, x2, y2 = self._new_box
            self._new_box_patch.set_bounds(
                min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
            self.canvas.draw_idle()
            return

        if not self._edit_mode or self._drag is None:
            return
        ox1, oy1, ox2, oy2 = self._drag["orig"]
        sx, sy = self._drag["start"]
        dx, dy = event.xdata - sx, event.ydata - sy
        corner = self._drag["corner"]

        if corner == "move":
            nx1, ny1, nx2, ny2 = ox1 + dx, oy1 + dy, ox2 + dx, oy2 + dy
        else:
            nx1, ny1, nx2, ny2 = ox1, oy1, ox2, oy2
            if "l" in corner:
                nx1 = ox1 + dx
            if "r" in corner:
                nx2 = ox2 + dx
            if "t" in corner:
                ny1 = oy1 + dy
            if "b" in corner:
                ny2 = oy2 + dy
            if nx1 > nx2:
                nx1, nx2 = nx2, nx1
            if ny1 > ny2:
                ny1, ny2 = ny2, ny1

        item = self._drag["item"]
        item["patch"].set_bounds(nx1, ny1, nx2 - nx1, ny2 - ny1)
        item["label"].set_position((nx1, max(0.0, ny1 - 4)))
        self._drag["live"] = (nx1, ny1, nx2, ny2)
        self.canvas.draw_idle()

    def _on_release(self, event):
        if self._add_mode and self._new_box is not None:
            x1, x2 = sorted(self._new_box[0::2])
            y1, y2 = sorted(self._new_box[1::2])
            self._new_box_patch.remove()
            self._new_box, self._new_box_patch = None, None
            if (x2 - x1) >= _MIN_BOX_SIZE and (y2 - y1) >= _MIN_BOX_SIZE:
                self.boxDrawn.emit(x1, y1, x2, y2)
            else:
                self.canvas.draw_idle()
            return

        if self._edit_mode and self._drag is not None:
            nx1, ny1, nx2, ny2 = self._drag["live"]
            det: Detection = self._drag["item"]["det"]
            det.x1, det.y1 = nx1 + self._col_off, ny1 + self._row_off
            det.x2, det.y2 = nx2 + self._col_off, ny2 + self._row_off
            det.polygon = None   # hand-edited -> plain rectangle from now on
            self._drag = None
            self.geometryChanged.emit()

    # -- public API --------------------------------------------------------
    def clear(self):
        for ax in (self.ax_gt, self.ax_pred):
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
        self.ax_gt.set_title("Ground truth")
        self.ax_pred.set_title("Predições")
        self._pred_items = []
        self.canvas.draw_idle()

    def set_tile(self, tile_rgb: np.ndarray,
                gt_features: List[Tuple[int, List[List[Tuple[float, float]]]]],
                pred_features: List[Tuple[Detection, float, float, float, float,
                                          Optional[List[Tuple[float, float]]]]],
                gt_loaded: bool, col_off: int = 0, row_off: int = 0):
        """gt_features: (class_id, rings) already in tile-local pixel coords.
        pred_features: (Detection, x1, y1, x2, y2, polygon) also tile-local
        -- the caller (CarouselView) does the global->local shift, since it
        already knows col_off/row_off; this widget only draws (and, in edit
        mode, shifts edits back to global using the same col_off/row_off)."""
        self._col_off, self._row_off = col_off, row_off
        self.ax_gt.clear()
        self.ax_pred.clear()
        for ax in (self.ax_gt, self.ax_pred):
            ax.imshow(tile_rgb, origin="upper")
            ax.set_xticks([])
            ax.set_yticks([])

        for cls_id, rings in gt_features:
            colour = _rgb01(cls_id)
            for ring in rings:
                if len(ring) < 3:
                    continue
                self.ax_gt.add_patch(MplPolygon(
                    ring, closed=True, fill=False, edgecolor=colour,
                    linewidth=1.8, linestyle="--"))

        self._pred_items = []
        for det, x1, y1, x2, y2, polygon in pred_features:
            colour = _rgb01(det.class_id)
            if polygon and len(polygon) >= 3:
                self.ax_pred.add_patch(MplPolygon(
                    polygon, closed=True, fill=False, edgecolor=colour, linewidth=1.8))
                label = self.ax_pred.text(
                    x1, max(0.0, y1 - 4), det.pred_id, color=colour, fontsize=7,
                    va="bottom", bbox=dict(facecolor="black", alpha=0.55, pad=1, lw=0))
                continue   # segmentation polygons aren't drag-editable (out of scope)

            rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                             edgecolor=colour, linewidth=1.8)
            self.ax_pred.add_patch(rect)
            label = self.ax_pred.text(
                x1, max(0.0, y1 - 4), det.pred_id, color=colour, fontsize=7,
                va="bottom", bbox=dict(facecolor="black", alpha=0.55, pad=1, lw=0))
            self._pred_items.append({"det": det, "patch": rect, "label": label})

        self.ax_gt.set_title(f"Ground truth ({len(gt_features)})")
        self.ax_pred.set_title(f"Predições ({len(pred_features)})")

        if not gt_loaded:
            self._overlay_text(self.ax_gt, self.NO_GT_LOADED_MSG)
        elif not gt_features:
            self._overlay_text(self.ax_gt, self.EMPTY_GT_MSG)

        self.canvas.draw_idle()

    def _overlay_text(self, ax, text: str):
        ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center",
                fontsize=11, color="white",
                bbox=dict(facecolor="black", alpha=0.6, pad=6))
