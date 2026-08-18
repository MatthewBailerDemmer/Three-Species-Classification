# -*- coding: utf-8 -*-
"""The classification pipeline: YOLOv12 crown detection + ResNet50 species
classification, mirroring the original notebook. torch/torchvision/resnet
weights are still loaded lazily in ensure_loaded(); ultralytics.YOLO is
imported eagerly at module load (main thread, before any QThread starts)
and kept for the life of the process."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.config import CLASSES
from app.models.detection import Detection



class Pipeline:
    def __init__(self, yolo_path: str, resnet_path: str, device: str = "auto"):
        self.yolo_path = yolo_path
        self.resnet_path = resnet_path
        self._device = device
        self.yolo = None
        self.resnet = None
        self._preprocess = None
        self._torch = None

    # -- device ----------------------------------------------------------
    @property
    def device(self) -> str:
        if self._device != "auto":
            return self._device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    # -- lazy load -------------------------------------------------------
    def ensure_loaded(self):
        if self.yolo is not None and self.resnet is not None:
            return

        import torch
        from torchvision import models, transforms
        self._torch = torch

        if not Path(self.yolo_path).exists():
            raise FileNotFoundError(f"YOLO weights not found:\n{self.yolo_path}")
        if not Path(self.resnet_path).exists():
            raise FileNotFoundError(f"ResNet weights not found:\n{self.resnet_path}")

        dev = self.device
        self.yolo = YOLO(self.yolo_path)

        net = models.resnet50(weights=None)
        net.fc = torch.nn.Linear(net.fc.in_features, len(CLASSES))
        state = torch.load(self.resnet_path, map_location=dev)
        if isinstance(state, dict) and "state_dict" in state and not any(
            k.startswith(("conv1", "fc", "layer")) for k in state.keys()
        ):
            state = state["state_dict"]
        net.load_state_dict(state)
        self.resnet = net.to(dev).eval()

        self._preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    # -- ResNet on one crop ---------------------------------------------
    def _classify_crop(self, crop_rgb: np.ndarray):
        torch = self._torch
        if crop_rgb.size == 0 or crop_rgb.shape[0] < 2 or crop_rgb.shape[1] < 2:
            return 0, 0.0
        t = self._preprocess(Image.fromarray(crop_rgb)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            p = torch.softmax(self.resnet(t), 1)
        cls = int(p.argmax())
        return cls, float(p[0, cls])

    # -- detection + classification on one tile -------------------------
    def infer_tile(self, tile_rgb: np.ndarray, conf: float, iou: float,
                   resnet_factor: float) -> List[Detection]:
        """Returns detections in TILE-LOCAL pixel coordinates."""
        self.ensure_loaded()
        bgr = tile_rgb[..., ::-1]                    # ultralytics expects BGR
        res = self.yolo(bgr, conf=conf, iou=iou, verbose=False)[0]

        seg_polys = None
        if getattr(res, "masks", None) is not None and res.masks is not None:
            try:
                seg_polys = [np.asarray(x) for x in res.masks.xy]
            except Exception:
                seg_polys = None

        h, w = tile_rgb.shape[:2]
        dets: List[Detection] = []
        for i, b in enumerate(res.boxes):
            x1, y1, x2, y2 = map(float, b.xyxy[0].cpu().numpy())
            # Clamp to the tile: YOLO occasionally returns coordinates a
            # pixel or two out of bounds. Discard boxes left degenerate by
            # the clamp (HANDOFF section 5, "Recorte pelo tile").
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            if x2 <= x1 or y2 <= y1:
                continue

            cls_yolo = int(b.cls[0])
            conf_yolo = float(b.conf[0])

            crop = tile_rgb[int(y1):int(y2), int(x1):int(x2)]
            cls_res, conf_res = self._classify_crop(crop)

            final_cls = cls_res if conf_res > conf_yolo * resnet_factor else cls_yolo
            final_cls = max(0, min(final_cls, len(CLASSES) - 1))

            poly = None
            if seg_polys is not None and i < len(seg_polys) and len(seg_polys[i]):
                poly = [(float(px), float(py)) for px, py in seg_polys[i]]

            dets.append(Detection(x1, y1, x2, y2, final_cls,
                                  conf_yolo, conf_res, poly,
                                  yolo_class_id=cls_yolo, resnet_class_id=cls_res,
                                  pred_class_id=final_cls))
        return dets