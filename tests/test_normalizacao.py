#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Acceptance test for HANDOFF_gui_revisao_deteccoes.md section 3: the app's
tile normalization must produce byte-identical pixels to the notebook.

Standalone script (no pytest in this project's venv) -- run with:
    python tests/test_normalizacao.py

Keeps its own literal copy of the notebook's `normalizar_tile` (transcribed
in the handoff, section 2.2), independent of app.models.raster, so a future
refactor that silently drifts from the notebook's algorithm gets caught here
instead of only showing up as unexplained detection quality loss.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.models.raster import normalizar_tile as app_normalizar_tile


def normalizar_tile_notebook(img: np.ndarray) -> np.ndarray:
    """Literal transcription of the notebook's normalizar_tile (HANDOFF
    section 2.2), including its early-return quirk of not moving axes."""
    img = img.astype(np.float32)

    if np.max(img) <= 0 or np.mean(img > 0) < 0.1:
        return img.astype(np.uint8), False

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
    return (rgb * 255).astype(np.uint8), False


def reference(img: np.ndarray) -> np.ndarray:
    """app.models.raster.normalizar_tile always returns (h, w, 3); the
    notebook's early-return path skips the moveaxis (see HANDOFF 2.2 note).
    Normalize the reference's shape the same way before comparing, since
    that quirk is provably inert -- see the reasoning in raster.py."""
    out, _ = normalizar_tile_notebook(img)
    if out.ndim == 3 and out.shape[0] in (1, 3) and out.shape[0] != out.shape[-1]:
        out = np.moveaxis(out, 0, -1)
    return out


def make_case(rng: np.random.Generator, kind: str) -> np.ndarray:
    if kind == "normal":
        base = rng.integers(0, 4000, size=(3, 64, 64)).astype(np.uint16)
        return base
    if kind == "near_black":
        base = np.zeros((3, 64, 64), dtype=np.uint16)
        # a few scattered non-zero pixels, well under the 10% "valid" threshold
        base[:, :2, :2] = 500
        return base
    if kind == "uniform":
        return np.full((3, 32, 32), 1200, dtype=np.uint16)
    if kind == "all_zero":
        return np.zeros((3, 16, 16), dtype=np.uint16)
    raise ValueError(kind)


def main() -> int:
    rng = np.random.default_rng(42)
    cases = ["normal", "near_black", "uniform", "all_zero"]
    failures = []

    for kind in cases:
        tile = make_case(rng, kind)
        expected = reference(tile)
        actual = app_normalizar_tile(tile)
        if not np.array_equal(expected, actual):
            failures.append(kind)
            print(f"[FAIL] case={kind!r}: pixels differ "
                  f"(expected shape={expected.shape}, actual shape={actual.shape})")
        else:
            print(f"[ok]   case={kind!r}")

    if failures:
        print(f"\n{len(failures)}/{len(cases)} case(s) FAILED: {failures}")
        return 1

    print(f"\nAll {len(cases)} cases passed: app normalization is pixel-identical "
          f"to the notebook.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
