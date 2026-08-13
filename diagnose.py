# -*- coding: utf-8 -*-
"""Diagnostic for the 'cannot import name YOLO' problem.
Run it with the SAME interpreter you launch the app with:

    .venv\\Scripts\\python.exe diagnose.py

Then paste the entire output back.
"""

import sys
import threading
import traceback


def banner(t):
    print("\n" + "=" * 60)
    print(t)
    print("=" * 60)


banner("INTERPRETER")
print("sys.executable :", sys.executable)
print("sys.version    :", sys.version.replace("\n", " "))
print("sys.path[0:5]  :")
for p in sys.path[:5]:
    print("   ", repr(p))


def describe_ultralytics(tag):
    import importlib
    try:
        u = importlib.import_module("ultralytics")
        print(f"[{tag}] ultralytics.__file__ =", getattr(u, "__file__", "?"))
        print(f"[{tag}] version              =", getattr(u, "__version__", "?"))
        print(f"[{tag}] YOLO-ish names        =",
              [n for n in dir(u) if "YOLO" in n.upper()])
        return u
    except Exception:
        print(f"[{tag}] importing 'ultralytics' package FAILED:")
        traceback.print_exc()
        return None


banner("1) PLAIN IMPORT (nothing else loaded first)")
describe_ultralytics("plain")
try:
    from ultralytics import YOLO  # noqa: F401
    print("[plain] from ultralytics import YOLO  ->  OK")
except Exception:
    print("[plain] from ultralytics import YOLO  ->  FAILED")
    traceback.print_exc()


banner("2) APP IMPORT ORDER (load the app's deps first, main thread)")
for mod in ["numpy", "PIL.Image", "torch", "rasterio", "geopandas",
            "matplotlib", "torchvision", "PySide6.QtWidgets"]:
    try:
        __import__(mod)
        print("   imported", mod)
    except Exception as e:
        print("   could NOT import", mod, "->", repr(e))

describe_ultralytics("after-deps")
try:
    from ultralytics import YOLO  # noqa: F401,F811
    print("[after-deps] from ultralytics import YOLO  ->  OK")
except Exception:
    print("[after-deps] from ultralytics import YOLO  ->  FAILED")
    traceback.print_exc()


banner("3) IMPORT INSIDE A WORKER THREAD (like the app does)")
def _worker():
    try:
        from ultralytics import YOLO  # noqa: F401,F811
        print("[thread] from ultralytics import YOLO  ->  OK")
    except Exception:
        print("[thread] from ultralytics import YOLO  ->  FAILED")
        traceback.print_exc()

t = threading.Thread(target=_worker)
t.start()
t.join()


banner("3b) IMPORT app.config DIRECTLY (exact real startup order), THEN ultralytics")
try:
    import app.config  # noqa: F401
    print("app.config imported OK")
    print("HAS_TORCH =", app.config.HAS_TORCH,
          " HAS_RASTERIO =", app.config.HAS_RASTERIO,
          " HAS_GEOPANDAS =", app.config.HAS_GEOPANDAS)
    print("FONT_PATH =", app.config._FONT_PATH)
except Exception:
    print("importing app.config FAILED:")
    traceback.print_exc()

describe_ultralytics("after-app.config")
try:
    from ultralytics import YOLO  # noqa: F401,F811
    print("[after-app.config] from ultralytics import YOLO  ->  OK")
except Exception:
    print("[after-app.config] from ultralytics import YOLO  ->  FAILED")
    traceback.print_exc()


banner("4) DUPLICATE INSTALL CHECK")
try:
    import importlib.metadata as md
    dists = [d for d in md.distributions()
             if (d.metadata.get("Name") or "").lower().startswith("ultralytics")]
    for d in dists:
        print("   found dist:", d.metadata.get("Name"), d.version,
              "->", getattr(d, "_path", "?"))
    if not dists:
        print("   no ultralytics dist metadata found (suspicious)")
except Exception:
    traceback.print_exc()

banner("4b) TOUCH torch.cuda BEFORE IMPORTING ultralytics (mirrors Pipeline.device)")
try:
    import torch
    print("torch.__version__       =", torch.__version__)
    print("torch.version.cuda      =", torch.version.cuda)
    avail = torch.cuda.is_available()
    print("torch.cuda.is_available() =", avail)
    if avail:
        print("torch.cuda.get_device_name(0) =", torch.cuda.get_device_name(0))
except Exception:
    print("touching torch.cuda FAILED:")
    traceback.print_exc()

describe_ultralytics("after-cuda-touch")
try:
    from ultralytics import YOLO  # noqa: F401,F811
    print("[after-cuda-touch] from ultralytics import YOLO  ->  OK")
except Exception:
    print("[after-cuda-touch] from ultralytics import YOLO  ->  FAILED")
    traceback.print_exc()


banner("4c) OPEN THE REAL RASTER FIRST, THEN IMPORT (mirrors InferenceWorker._run)")
if len(sys.argv) > 1:
    raster_path = sys.argv[1]
    try:
        import rasterio
        from rasterio.windows import Window
        src = rasterio.open(raster_path)
        print("opened raster:", raster_path, "size:", src.width, "x", src.height)
        arr = src.read(window=Window(0, 0, min(256, src.width), min(256, src.height)))
        print("read a window OK, shape:", arr.shape)
        src.close()
    except Exception:
        print("opening/reading the raster FAILED:")
        traceback.print_exc()

    describe_ultralytics("after-raster-open")
    try:
        from ultralytics import YOLO  # noqa: F401,F811
        print("[after-raster-open] from ultralytics import YOLO  ->  OK")
    except Exception:
        print("[after-raster-open] from ultralytics import YOLO  ->  FAILED")
        traceback.print_exc()
else:
    print("skipped: run as  .venv\\Scripts\\python.exe diagnose.py <path-to-your-raster>")
    print("(use the SAME .tif you were classifying when the app failed)")


banner("5) IMPORT INSIDE A REAL QThread (moveToThread + running event loop)")
try:
    from PySide6.QtCore import QObject, QThread, QTimer
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)

    class _QWorker(QObject):
        def run(self):
            try:
                from ultralytics import YOLO  # noqa: F401,F811
                print("[qthread] from ultralytics import YOLO  ->  OK")
            except Exception:
                print("[qthread] from ultralytics import YOLO  ->  FAILED")
                traceback.print_exc()
            finally:
                app.quit()

    worker = _QWorker()
    qthread = QThread()
    worker.moveToThread(qthread)
    qthread.started.connect(worker.run)
    QTimer.singleShot(15000, app.quit)  # safety timeout
    qthread.start()
    app.exec()
    qthread.quit()
    qthread.wait()
except Exception:
    traceback.print_exc()


print("\nDONE — please copy everything above.")
