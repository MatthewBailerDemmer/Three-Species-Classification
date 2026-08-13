#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tree Species Classification over ArcGIS / ArcMap rasters — entry point.

Run:  python main.py
"""

import sys

# Must be imported before anything from PySide6/shiboken6. Once shiboken's
# signature-loader meta_path hook is installed, it inspects every freshly
# imported module's source; ultralytics.YOLO lazily pulls in
# matplotlib -> dateutil -> six.moves (a synthetic module with no real
# source), and that inspection crashes with an unrelated AttributeError
# that masquerades as "cannot import name 'YOLO' from ultralytics". Loading
# ultralytics first means everything it pulls in is already cached by the
# time PySide6 installs the hook, so it's never triggered.
from ultralytics import YOLO  # noqa: F401

from PySide6.QtWidgets import QApplication

from app.controllers.main_controller import MainController
from app.views.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Tree Species ArcGIS Classifier")
    

    window = MainWindow()
    controller = MainController(window)
    window._controller = controller     # keep a reference alive for the app's life

    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
