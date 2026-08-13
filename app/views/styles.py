# -*- coding: utf-8 -*-
"""Qt style sheet for the application (view layer)."""

STYLESHEET = """
QMainWindow { background:#0f1117; }
QWidget { color:#e6e8ee; font-size:14px; }
QPushButton {
    background:#2a2f42; border:1px solid #3a4160; border-radius:8px;
    padding:8px 14px;
}
QPushButton:hover:enabled { background:#343b55; }
QPushButton:disabled { color:#7a8099; background:#20232f; border-color:#2a2f42; }
QToolButton { background:#2a2f42; border:1px solid #3a4160; border-radius:6px; padding:4px 8px; }
QCheckBox { color:#c7cce0; }
#fileLabel { color:#aab0c6; padding:4px 8px; background:#161a24; border-radius:6px; }
#infoLabel { color:#8b93ad; }
#statusLabel { color:#9aa2bd; font-style:italic; }
#viewer { background:#12151d; border:1px solid #232838; border-radius:12px; }
#canvas { background:#0b0d13; border-radius:8px; }
#indexLabel { min-width:120px; color:#c7cce0; font-weight:600; }
QProgressBar { border:1px solid #3a4160; border-radius:8px; background:#161a24; height:22px; }
QProgressBar::chunk { background:#4f7cff; border-radius:7px; }
QListWidget#strip { background:#0b0d13; border:1px solid #232838; border-radius:8px; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background:#161a24; border:1px solid #3a4160; border-radius:6px; padding:4px 6px;
}
QDialog { background:#12151d; }
"""
