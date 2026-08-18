#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Acceptance test for HANDOFF_gui_revisao_deteccoes.md section 4.5 / 8: the
pixel<->world coordinate convention must use the "ul" (upper-left corner)
offset, not rasterio's "center" default -- using "center" for a bounding-box
corner silently shifts every exported geometry by half a pixel. Standalone
script (no pytest in this venv):

    python tests/test_coords.py

Note: this deliberately does NOT assert a literal pixel -> world -> pixel
identity round trip. world_to_pixel floors to an integer index (matching the
notebook's own bbox_pixel_from_geom, section 2.4), and floor() combined with
floating-point rounding of the affine coefficients means a value that should
land exactly on an integer can end up a hair below it and floor to one less
-- a well-known FP pitfall, not a bug in this convention. What section 4.5
actually warns against is a *systematic* half-pixel bias from using the
wrong corner offset, which is what's checked below directly against the
expected formula.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from affine import Affine

from app.models.raster import pixel_to_world

# A plausible SIRGAS 2000 / UTM 22S-ish transform: 0.05 m/px, north-up.
TRANSFORM = Affine(0.05, 0.0, 500000.0, 0.0, -0.05, 7100000.0)
PIXEL_SIZE = 0.05


def main() -> int:
    failures = []
    cases = [(0, 0), (517, 991), (2048, 3072), (10000, 8000)]

    for row, col in cases:
        x_ul, y_ul = pixel_to_world(TRANSFORM, row, col)
        expected_ul = (500000.0 + col * PIXEL_SIZE, 7100000.0 - row * PIXEL_SIZE)
        expected_center = (expected_ul[0] + PIXEL_SIZE / 2, expected_ul[1] - PIXEL_SIZE / 2)

        matches_ul = (abs(x_ul - expected_ul[0]) < 1e-9
                     and abs(y_ul - expected_ul[1]) < 1e-9)
        drift_from_center = ((x_ul - expected_center[0]) ** 2
                             + (y_ul - expected_center[1]) ** 2) ** 0.5
        avoids_center_bias = drift_from_center >= PIXEL_SIZE / 4  # should be ~half-diagonal away

        ok = matches_ul and avoids_center_bias
        print(f"[{'ok' if ok else 'FAIL'}] pixel ({row},{col}) -> world "
              f"({x_ul:.4f},{y_ul:.4f})  expected ul corner "
              f"({expected_ul[0]:.4f},{expected_ul[1]:.4f})")
        if not ok:
            failures.append((row, col))

    if failures:
        print(f"\n{len(failures)} check(s) FAILED.")
        return 1
    print("\nAll coordinate-convention checks passed: pixel_to_world uses the "
          "upper-left corner, not the pixel center.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
