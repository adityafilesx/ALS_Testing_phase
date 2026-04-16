import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import numpy as np
import math
import threading
from flask import Flask, render_template, Response, request, jsonify
import webbrowser
import time
import urllib.parse
import sys
import os
from collections import deque

# --- PyQt5 IMPORTS FOR NATIVE OVERLAY ---
try:
    from PyQt5 import QtWidgets, QtGui, QtCore, QtTest
    PYQT5_AVAILABLE = True
except ImportError:
    PYQT5_AVAILABLE = False
    print("WARNING: PyQt5 not installed. Native desktop overlay will not be available.")
    print("Install with: pip install PyQt5")

# --- TWILIO IMPORT (Optional) ---
try:
    from twilio.rest import Client
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False

# --- FATIGUE MONITORING SYSTEM ---
from fatigue_monitor import fatigue_monitor

# --- VOICE COMMAND AUTOMATION ---
from voice_commands import voice_executor

app = Flask(__name__)

# --- CONFIGURATION ---
pyautogui.FAILSAFE = False

# Screen settings
SCREEN_W, SCREEN_H = pyautogui.size()
CENTER_X = SCREEN_W // 2
CENTER_Y = SCREEN_H // 2

# Native overlay placement
TOP_MARGIN = 24
BAR_HEIGHT = 100
PANEL_TOP_OFFSET = TOP_MARGIN + BAR_HEIGHT + 18

# Head-pose tracking settings (accessible speed)
FILTER_LENGTH = 12  # More frames = smoother cursor
YAW_DEGREES = 25    # Degrees left/right to reach screen edge
PITCH_DEGREES = 18  # Degrees up/down to reach screen edge

# Axis inversion flags (correct camera mirroring)
# Set True to invert axis: look LEFT -> cursor LEFT, look RIGHT -> cursor RIGHT
INVERT_X = True    # Invert horizontal (for front-facing camera mirror correction)
INVERT_Y = False   # Invert vertical (usually not needed)

# Blink Settings (tuned for reliable 2-blink click)
BLINK_THRESH = 0.2
BLINK_DURATION_MIN = 0.15  # Minimum blink hold time (150ms)
BLINK_COOLDOWN = 0.25      # Time between blinks
BLINKS_TO_CLICK = 2        # Require 2 blinks to trigger click
BLINK_WINDOW = 1.5         # 1.5 second window to complete 2 blinks

# Face landmark indices for bounding box (from MonitorTracking.py)
LANDMARKS = {
    "left": 234,
    "right": 454,
    "top": 10,
    "bottom": 152,
    "front": 1,
}

# Configurable Settings
SETTINGS = {
    "emergency_contact": "+916387533207",
    "cursor_scope": 1.0,
    "blink_sensitivity": BLINK_THRESH,
    "cursor_speed": 0.15,  # Ultra slow for users with severe medical conditions
    "overlay_enabled": True,
    "mouse_control_enabled": True
}

# EMA smoothing for cursor position
prev_screen_x = CENTER_X
prev_screen_y = CENTER_Y

# Calibration offsets
calibration_offset_yaw = 0
calibration_offset_pitch = 0
calibration_lock = threading.Lock()

# Ray smoothing buffers
ray_origins = deque(maxlen=FILTER_LENGTH)
ray_directions = deque(maxlen=FILTER_LENGTH)

# Shared mouse target position (thread-safe)
mouse_target = [CENTER_X, CENTER_Y]
mouse_lock = threading.Lock()

# Latest preview frame for native camera overlay
latest_preview_frame = None
latest_preview_lock = threading.Lock()

# UI-only setting for keyboard lock delay indicator
LOCK_DELAY = 1.5

# Debug HUD for blink->click routing
DEBUG_BLINK_HUD = False

# Qt bridge for blink->widget click routing in native overlay mode
gaze_click_bridge = None
cursor_overlay_widget = None
blink_debug_overlay_widget = None

# --- TWILIO CREDENTIALS (Optional) ---
from dotenv import load_dotenv  # pyright: ignore[reportMissingImports]
load_dotenv()
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH = os.getenv("TWILIO_AUTH")
TWILIO_PHONE = os.getenv("TWILIO_PHONE")

# --- CURSOR CIRCLE OVERLAY (from CursorCircle.py) ---
if PYQT5_AVAILABLE:
    class CursorOverlay(QtWidgets.QWidget):
        def __init__(self, radius=80):
            super().__init__()
            self.radius = radius
            self.diameter = 2 * self.radius + 4
            self.setWindowFlags(
                QtCore.Qt.FramelessWindowHint |
                QtCore.Qt.WindowStaysOnTopHint |
                QtCore.Qt.Window |
                QtCore.Qt.X11BypassWindowManagerHint
            )
            self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
            self.setAttribute(QtCore.Qt.WA_NoSystemBackground)
            # This ring is visual-only and must never steal clicks from overlay buttons.
            self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
            if hasattr(QtCore.Qt, "WindowTransparentForInput"):
                self.setWindowFlag(QtCore.Qt.WindowTransparentForInput, True)
            self.setFixedSize(self.diameter, self.diameter)

            self.label = QtWidgets.QLabel(self)
            self.label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
            self.label.setGeometry(0, 0, self.diameter, self.diameter)

            self.timer = QtCore.QTimer()
            self.timer.timeout.connect(self.update_position)
            self.timer.start(10)

        def update_position(self):
            if SETTINGS.get("overlay_enabled", True):
                x, y = pyautogui.position()
                self.move(x - self.radius, y - self.radius)
                self.draw_circle()
                self.show()
                self.raise_()
            else:
                self.hide()

        def draw_circle(self):
            img = np.zeros((self.diameter, self.diameter, 4), dtype=np.uint8)
            cv2.circle(img, (self.radius + 2, self.radius + 2), self.radius - 5, (0, 255, 0, 255), 10)
            qimg = QtGui.QImage(img.data, self.diameter, self.diameter, QtGui.QImage.Format_RGBA8888)
            pixmap = QtGui.QPixmap.fromImage(qimg)
            self.label.setPixmap(pixmap)


if PYQT5_AVAILABLE:
    class BlinkDebugOverlay(QtWidgets.QWidget):
        """Small always-on-top HUD to inspect blink click routing in real time."""

        def __init__(self):
            super().__init__()
            self.setWindowFlags(
                QtCore.Qt.FramelessWindowHint |
                QtCore.Qt.WindowStaysOnTopHint |
                QtCore.Qt.Tool |
                QtCore.Qt.X11BypassWindowManagerHint
            )
            self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
            self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
            if hasattr(QtCore.Qt, "WindowTransparentForInput"):
                self.setWindowFlag(QtCore.Qt.WindowTransparentForInput, True)

            width = min(760, max(420, SCREEN_W - 40))
            height = 176
            self.setFixedSize(width, height)

            root = QtWidgets.QVBoxLayout(self)
            root.setContentsMargins(0, 0, 0, 0)

            shell = QtWidgets.QFrame(self)
            shell.setStyleSheet("""
                QFrame {
                    background: rgba(10, 16, 26, 225);
                    border: 2px solid #ff8b57;
                    border-radius: 12px;
                }
            """)
            root.addWidget(shell)

            shell_layout = QtWidgets.QVBoxLayout(shell)
            shell_layout.setContentsMargins(12, 10, 12, 10)
            shell_layout.setSpacing(4)

            title = QtWidgets.QLabel("BLINK DEBUG HUD", shell)
            title.setStyleSheet("color:#ffb38f; font-size:16px; font-weight:700; letter-spacing:1px;")
            shell_layout.addWidget(title)

            self.label = QtWidgets.QLabel("Waiting for blink events...", shell)
            self.label.setWordWrap(True)
            self.label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
            self.label.setStyleSheet(
                "color:#e9f5ff; font-size:13px; font-family:'Consolas'; line-height:1.3em;"
            )
            shell_layout.addWidget(self.label, 1)

            self.move(20, TOP_MARGIN + BAR_HEIGHT + 20)

        def set_message(self, text):
            self.label.setText(text)


if PYQT5_AVAILABLE:
    class DraggableOverlayWidget(QtWidgets.QWidget):
        """Frameless always-on-top overlay base widget pinned to fixed coordinates."""

        def __init__(self, width, height):
            super().__init__()
            self.setWindowFlags(
                QtCore.Qt.FramelessWindowHint |
                QtCore.Qt.WindowStaysOnTopHint |
                QtCore.Qt.Window |
                QtCore.Qt.X11BypassWindowManagerHint
            )
            self.setWindowState(QtCore.Qt.WindowNoState)
            self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
            self.setFixedSize(width, height)
            self._fixed_position = None

            # Keep overlay pinned and visible above other apps/tabs.
            self.pin_timer = QtCore.QTimer(self)
            self.pin_timer.timeout.connect(self._enforce_pin_and_topmost)
            self.pin_timer.start(450)

        def set_fixed_position(self, x, y):
            self._fixed_position = QtCore.QPoint(int(x), int(y))
            self.move(self._fixed_position)

        def _enforce_pin_and_topmost(self):
            if self._fixed_position is not None and self.pos() != self._fixed_position:
                self.move(self._fixed_position)
            if self.isVisible():
                self.raise_()


    class OverlayPanelBase(DraggableOverlayWidget):
        """Floating module window with title and close button."""

        def __init__(self, title, width=None, height=None):
            panel_w = width or min(1800, int(SCREEN_W * 0.94))
            panel_h = height or min(1060, int(SCREEN_H * 0.9))
            super().__init__(panel_w, panel_h)

            root = QtWidgets.QVBoxLayout(self)
            root.setContentsMargins(0, 0, 0, 0)

            self.shell = QtWidgets.QFrame(self)
            self.shell.setObjectName("panelShell")
            root.addWidget(self.shell)

            shell_layout = QtWidgets.QVBoxLayout(self.shell)
            shell_layout.setContentsMargins(0, 0, 0, 0)
            shell_layout.setSpacing(0)

            self.header = QtWidgets.QFrame(self.shell)
            self.header.setObjectName("panelHeader")
            header_layout = QtWidgets.QHBoxLayout(self.header)
            header_layout.setContentsMargins(16, 10, 10, 10)

            self.title_label = QtWidgets.QLabel(title, self.header)
            self.title_label.setObjectName("panelTitle")
            header_layout.addWidget(self.title_label)
            header_layout.addStretch(1)

            close_btn = QtWidgets.QPushButton("✕", self.header)
            close_btn.setObjectName("closeBtn")
            close_btn.setFixedSize(48, 48)
            close_btn.clicked.connect(self.hide)
            header_layout.addWidget(close_btn)

            self.body = QtWidgets.QFrame(self.shell)
            self.body.setObjectName("panelBody")
            self.body_layout = QtWidgets.QVBoxLayout(self.body)
            self.body_layout.setContentsMargins(20, 18, 20, 20)
            self.body_layout.setSpacing(14)

            shell_layout.addWidget(self.header)
            shell_layout.addWidget(self.body, 1)

            self.setStyleSheet("""
                QFrame#panelShell {
                    background-color: rgba(10, 16, 26, 236);
                    border: 2px solid #2f4b69;
                    border-radius: 18px;
                }
                QFrame#panelHeader {
                    background-color: rgba(8, 13, 21, 245);
                    border-bottom: 2px solid #2f4b69;
                    border-top-left-radius: 16px;
                    border-top-right-radius: 16px;
                }
                QLabel#panelTitle {
                    color: #2dd4ff;
                    font-size: 24px;
                    font-weight: 700;
                    letter-spacing: 1px;
                }
                QPushButton#closeBtn {
                    background: rgba(33, 49, 69, 230);
                    color: #e7f3ff;
                    border: 2px solid #365270;
                    border-radius: 24px;
                    font-size: 20px;
                    font-weight: 700;
                }
                QPushButton#closeBtn:hover {
                    color: #2dd4ff;
                    border-color: #2dd4ff;
                }
            """)

            self.set_fixed_position((SCREEN_W - self.width()) // 2, PANEL_TOP_OFFSET)
            self.hide()


    class KeyboardOverlayPanel(OverlayPanelBase):
        def __init__(self):
            super().__init__(
                "KEYBOARD MODULE",
                width=min(1620, int(SCREEN_W * 0.9)),
                height=min(760, int(SCREEN_H * 0.75)),
            )

            self.caps_lock = False
            self.shift = False
            self.caps_btn = None
            self.shift_buttons = []
            self.dynamic_buttons = []

            wrapper = QtWidgets.QHBoxLayout()
            wrapper.setSpacing(14)
            self.body_layout.addLayout(wrapper, 1)

            left = QtWidgets.QVBoxLayout()
            left.setSpacing(8)
            wrapper.addLayout(left, 4)

            right = QtWidgets.QVBoxLayout()
            right.setSpacing(10)
            wrapper.addLayout(right, 1)

            self.text_area = QtWidgets.QTextEdit(self.body)
            self.text_area.setObjectName("textArea")
            self.text_area.setFixedHeight(104)
            self.text_area.setPlaceholderText("> TYPE WITH GAZE + BLINK")
            left.addWidget(self.text_area)

            keyboard_rows = QtWidgets.QVBoxLayout()
            keyboard_rows.setSpacing(8)
            left.addLayout(keyboard_rows, 1)

            self.setStyleSheet(self.styleSheet() + """
                QTextEdit#textArea {
                    background: rgba(3, 10, 16, 235);
                    color: #dff6ff;
                    border: 2px solid #2f4b69;
                    border-radius: 12px;
                    font-family: 'Consolas';
                    font-size: 20px;
                    padding: 8px;
                }
                QTextEdit#textArea:focus {
                    border-color: #2dd4ff;
                }
                QPushButton#keyBtn {
                    min-height: 56px;
                    border: 2px solid #365472;
                    border-radius: 10px;
                    background: rgba(29, 43, 63, 235);
                    color: #eef7ff;
                    font-size: 18px;
                    font-weight: 700;
                }
                QPushButton#keyBtn:hover {
                    border-color: #2dd4ff;
                    color: #2dd4ff;
                }
                QPushButton#keyBtn[active="true"] {
                    border-color: #2dd4ff;
                    color: #2dd4ff;
                    background: rgba(45, 212, 255, 50);
                }
                QPushButton#actionBtn {
                    min-height: 60px;
                    border: 2px solid #365472;
                    border-radius: 12px;
                    background: rgba(29, 43, 63, 235);
                    color: #eef7ff;
                    font-size: 18px;
                    font-weight: 700;
                    text-align: left;
                    padding-left: 14px;
                }
                QPushButton#actionBtn:hover {
                    border-color: #2dd4ff;
                    color: #2dd4ff;
                }
            """)

            width_map = {
                "sm": 72,
                "default": 78,
                "lg": 118,
                "xl": 150,
                "space": 360,
            }

            def build_row(specs):
                row_layout = QtWidgets.QHBoxLayout()
                row_layout.setSpacing(8)
                for spec in specs:
                    btn = self._build_key_button(
                        label=spec["label"],
                        key=spec["key"],
                        key_width=width_map.get(spec.get("size", "default"), 78),
                        shift_symbol=spec.get("shift"),
                    )
                    row_layout.addWidget(btn)
                row_layout.addStretch(1)
                keyboard_rows.addLayout(row_layout)

            build_row([
                {"label": "`", "key": "`", "shift": "~"},
                {"label": "1", "key": "1", "shift": "!"},
                {"label": "2", "key": "2", "shift": "@"},
                {"label": "3", "key": "3", "shift": "#"},
                {"label": "4", "key": "4", "shift": "$"},
                {"label": "5", "key": "5", "shift": "%"},
                {"label": "6", "key": "6", "shift": "^"},
                {"label": "7", "key": "7", "shift": "&"},
                {"label": "8", "key": "8", "shift": "*"},
                {"label": "9", "key": "9", "shift": "("},
                {"label": "0", "key": "0", "shift": ")"},
                {"label": "-", "key": "-", "shift": "_"},
                {"label": "=", "key": "=", "shift": "+"},
                {"label": "Backspace", "key": "Backspace", "size": "xl"},
            ])

            build_row([
                {"label": "Tab", "key": "Tab", "size": "lg"},
                {"label": "q", "key": "q"},
                {"label": "w", "key": "w"},
                {"label": "e", "key": "e"},
                {"label": "r", "key": "r"},
                {"label": "t", "key": "t"},
                {"label": "y", "key": "y"},
                {"label": "u", "key": "u"},
                {"label": "i", "key": "i"},
                {"label": "o", "key": "o"},
                {"label": "p", "key": "p"},
                {"label": "[", "key": "[", "shift": "{"},
                {"label": "]", "key": "]", "shift": "}"},
                {"label": "\\", "key": "\\", "shift": "|"},
            ])

            build_row([
                {"label": "Caps", "key": "Caps", "size": "xl"},
                {"label": "a", "key": "a"},
                {"label": "s", "key": "s"},
                {"label": "d", "key": "d"},
                {"label": "f", "key": "f"},
                {"label": "g", "key": "g"},
                {"label": "h", "key": "h"},
                {"label": "j", "key": "j"},
                {"label": "k", "key": "k"},
                {"label": "l", "key": "l"},
                {"label": ";", "key": ";", "shift": ":"},
                {"label": "'", "key": "'", "shift": "\""},
                {"label": "Enter", "key": "Enter", "size": "xl"},
            ])

            build_row([
                {"label": "Shift", "key": "Shift", "size": "xl"},
                {"label": "z", "key": "z"},
                {"label": "x", "key": "x"},
                {"label": "c", "key": "c"},
                {"label": "v", "key": "v"},
                {"label": "b", "key": "b"},
                {"label": "n", "key": "n"},
                {"label": "m", "key": "m"},
                {"label": ",", "key": ",", "shift": "<"},
                {"label": ".", "key": ".", "shift": ">"},
                {"label": "/", "key": "/", "shift": "?"},
                {"label": "Shift", "key": "Shift", "size": "xl"},
            ])

            build_row([
                {"label": "Ctrl", "key": "Ctrl", "size": "lg"},
                {"label": "Win", "key": "Win", "size": "sm"},
                {"label": "Alt", "key": "Alt", "size": "sm"},
                {"label": "Space", "key": "Space", "size": "space"},
                {"label": "Alt", "key": "Alt", "size": "sm"},
                {"label": "Menu", "key": "Menu", "size": "sm"},
                {"label": "←", "key": "Left", "size": "sm"},
                {"label": "→", "key": "Right", "size": "sm"},
                {"label": "CLR", "key": "Clear", "size": "lg"},
            ])

            google_btn = QtWidgets.QPushButton("SEARCH GOOGLE")
            google_btn.setObjectName("actionBtn")
            google_btn.clicked.connect(lambda: perform_action_internal("google", self.text_value()))
            right.addWidget(google_btn)

            yt_btn = QtWidgets.QPushButton("SEARCH YOUTUBE")
            yt_btn.setObjectName("actionBtn")
            yt_btn.clicked.connect(lambda: perform_action_internal("youtube", self.text_value()))
            right.addWidget(yt_btn)

            ext_btn = QtWidgets.QPushButton("TYPE EXTERNAL")
            ext_btn.setObjectName("actionBtn")
            ext_btn.clicked.connect(lambda: perform_action_internal("type_external", self.text_value()))
            right.addWidget(ext_btn)
            right.addStretch(1)

            self._refresh_key_labels()
            self._refresh_modifier_visuals()

        def _build_key_button(self, label, key, key_width=78, shift_symbol=None):
            btn = QtWidgets.QPushButton(label)
            btn.setObjectName("keyBtn")
            btn.setMinimumWidth(key_width)
            btn.setFixedHeight(56)
            btn.clicked.connect(lambda _=False, value=key, alt=shift_symbol: self._on_key_press(value, alt))

            if key == "Caps":
                self.caps_btn = btn
            if key == "Shift":
                self.shift_buttons.append(btn)

            if (len(key) == 1 and key.isprintable()) or shift_symbol is not None:
                self.dynamic_buttons.append((btn, key, shift_symbol))

            return btn

        def _display_for_key(self, key, shift_symbol=None):
            if len(key) == 1 and key.isalpha():
                return key.upper() if (self.caps_lock or self.shift) else key.lower()
            if self.shift and shift_symbol:
                return shift_symbol
            return key

        def _resolve_char(self, key, shift_symbol=None):
            if len(key) == 1 and key.isalpha():
                return key.upper() if (self.caps_lock ^ self.shift) else key.lower()
            if self.shift and shift_symbol:
                return shift_symbol
            return key

        def _refresh_key_labels(self):
            for btn, key, shift_symbol in self.dynamic_buttons:
                btn.setText(self._display_for_key(key, shift_symbol))

        def _refresh_modifier_visuals(self):
            if self.caps_btn is not None:
                self.caps_btn.setProperty("active", self.caps_lock)
                self.caps_btn.style().unpolish(self.caps_btn)
                self.caps_btn.style().polish(self.caps_btn)
            for btn in self.shift_buttons:
                btn.setProperty("active", self.shift)
                btn.style().unpolish(btn)
                btn.style().polish(btn)

        def _on_key_press(self, key, shift_symbol=None):
            if key == "Backspace":
                self.backspace()
                return
            if key == "Tab":
                self.insert_text("\t")
                return
            if key == "Enter":
                self.insert_text("\n")
                return
            if key == "Space":
                self.insert_text(" ")
                if self.shift:
                    self.shift = False
                    self._refresh_modifier_visuals()
                    self._refresh_key_labels()
                return
            if key == "Caps":
                self.caps_lock = not self.caps_lock
                self._refresh_modifier_visuals()
                self._refresh_key_labels()
                return
            if key == "Shift":
                self.shift = not self.shift
                self._refresh_modifier_visuals()
                self._refresh_key_labels()
                return
            if key == "Clear":
                self.clear_text()
                return
            if key == "Left":
                self.move_cursor(-1)
                return
            if key == "Right":
                self.move_cursor(1)
                return
            if key in {"Ctrl", "Alt", "Win", "Menu"}:
                return

            self.insert_text(self._resolve_char(key, shift_symbol))
            if self.shift:
                self.shift = False
                self._refresh_modifier_visuals()
                self._refresh_key_labels()

        def text_value(self):
            return self.text_area.toPlainText()

        def insert_text(self, value):
            self.text_area.insertPlainText(value)
            self.text_area.setFocus()

        def backspace(self):
            cursor = self.text_area.textCursor()
            cursor.deletePreviousChar()
            self.text_area.setTextCursor(cursor)
            self.text_area.setFocus()

        def clear_text(self):
            self.text_area.clear()
            self.text_area.setFocus()

        def move_cursor(self, delta):
            cursor = self.text_area.textCursor()
            pos = max(0, min(len(self.text_value()), cursor.position() + delta))
            cursor.setPosition(pos)
            self.text_area.setTextCursor(cursor)
            self.text_area.setFocus()


    class CameraOverlayPanel(OverlayPanelBase):
        def __init__(self):
            super().__init__("CAMERA MODULE", width=min(1300, int(SCREEN_W * 0.82)), height=min(860, int(SCREEN_H * 0.82)))

            self.video_label = QtWidgets.QLabel("Camera feed initializing...", self.body)
            self.video_label.setAlignment(QtCore.Qt.AlignCenter)
            self.video_label.setStyleSheet("""
                background: rgba(5, 9, 14, 235);
                border: 2px solid #2f4b69;
                border-radius: 12px;
                color: #9fb6cf;
                font-size: 20px;
            """)
            self.body_layout.addWidget(self.video_label, 1)

            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.refresh_frame)
            self.timer.start(40)

        def refresh_frame(self):
            with latest_preview_lock:
                frame = None if latest_preview_frame is None else latest_preview_frame.copy()
            if frame is None:
                return

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, c = rgb.shape
            qimg = QtGui.QImage(rgb.data, w, h, c * w, QtGui.QImage.Format_RGB888)
            pixmap = QtGui.QPixmap.fromImage(qimg).scaled(
                self.video_label.width(),
                self.video_label.height(),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation
            )
            self.video_label.setPixmap(pixmap)


    class EmergencyOverlayPanel(OverlayPanelBase):
        def __init__(self):
            super().__init__("EMERGENCY MODULE", width=min(1100, int(SCREEN_W * 0.72)), height=min(760, int(SCREEN_H * 0.72)))

            contact_layout = QtWidgets.QHBoxLayout()
            self.contact_input = QtWidgets.QLineEdit(self.body)
            self.contact_input.setPlaceholderText("Enter emergency contact (+countrycode)")
            self.contact_input.setText(SETTINGS.get("emergency_contact", ""))
            self.contact_input.setStyleSheet("""
                min-height: 58px;
                border: 2px solid #355173;
                border-radius: 10px;
                background: rgba(8, 13, 20, 240);
                color: #eef8ff;
                font-size: 20px;
                padding: 0 12px;
            """)
            contact_layout.addWidget(self.contact_input, 1)

            save_btn = QtWidgets.QPushButton("SET CONTACT")
            save_btn.setFixedHeight(58)
            save_btn.clicked.connect(self.save_contact)
            save_btn.setStyleSheet("""
                border: 2px solid #355173;
                border-radius: 10px;
                background: rgba(29, 43, 63, 235);
                color: #eef8ff;
                font-size: 18px;
                font-weight: 700;
                padding: 0 18px;
            """)
            contact_layout.addWidget(save_btn)
            self.body_layout.addLayout(contact_layout)

            grid = QtWidgets.QGridLayout()
            grid.setSpacing(12)
            self.body_layout.addLayout(grid, 1)

            def emergency_btn(label, callback, row, col):
                btn = QtWidgets.QPushButton(label)
                btn.setMinimumHeight(102)
                btn.clicked.connect(callback)
                btn.setStyleSheet("""
                    border: 2px solid #7c3f3f;
                    border-radius: 12px;
                    background: rgba(108, 32, 32, 230);
                    color: #ffdcdc;
                    font-size: 22px;
                    font-weight: 700;
                """)
                grid.addWidget(btn, row, col)

            emergency_btn("MSG CONTACT", self.msg_contact, 0, 0)
            emergency_btn("CALL CONTACT", self.call_contact, 0, 1)
            emergency_btn("DIAL 100", lambda: perform_action_internal("emergency_police"), 1, 0)
            emergency_btn("DIAL 112", lambda: perform_action_internal("emergency_ambulance"), 1, 1)

            self.status = QtWidgets.QLabel("Emergency actions ready.", self.body)
            self.status.setStyleSheet("color:#9fb6cf; font-size:18px;")
            self.body_layout.addWidget(self.status)

        def save_contact(self):
            value = self.contact_input.text().strip()
            if not value:
                self.status.setText("Enter a valid contact number.")
                return
            SETTINGS["emergency_contact"] = value
            self.status.setText(f"Emergency contact saved: {value}")

        def msg_contact(self):
            self.save_contact()
            if not SETTINGS.get("emergency_contact"):
                self.status.setText("Set contact before sending message.")
                return
            threading.Thread(
                target=auto_send_whatsapp,
                args=(SETTINGS["emergency_contact"], "SOS! I need help. Sent via Intentix."),
                daemon=True
            ).start()
            self.status.setText("Emergency message flow started.")

        def call_contact(self):
            self.save_contact()
            if not SETTINGS.get("emergency_contact"):
                self.status.setText("Set contact before calling.")
                return
            perform_action_internal("emergency_call")
            self.status.setText("Emergency call triggered.")


    class ControlOverlayPanel(OverlayPanelBase):
        def __init__(self):
            super().__init__("CONTROL MODULE", width=min(1100, int(SCREEN_W * 0.72)), height=min(760, int(SCREEN_H * 0.72)))

            self.speed_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self.body)
            self.speed_slider.setRange(3, 15)
            self.speed_slider.setValue(int(SETTINGS.get("cursor_speed", 0.5) * 10))

            self.blink_spin = QtWidgets.QDoubleSpinBox(self.body)
            self.blink_spin.setRange(0.15, 0.35)
            self.blink_spin.setSingleStep(0.01)
            self.blink_spin.setValue(float(SETTINGS.get("blink_sensitivity", BLINK_THRESH)))

            self.lock_delay_spin = QtWidgets.QDoubleSpinBox(self.body)
            self.lock_delay_spin.setRange(0.5, 5.0)
            self.lock_delay_spin.setSingleStep(0.1)
            self.lock_delay_spin.setValue(LOCK_DELAY)

            self.status = QtWidgets.QLabel("Control settings ready.", self.body)
            self.status.setStyleSheet("color:#9fb6cf; font-size:18px;")

            for label_text, widget in [
                ("Cursor Speed", self.speed_slider),
                ("Blink Sensitivity", self.blink_spin),
                ("Lock Delay (seconds)", self.lock_delay_spin),
            ]:
                label = QtWidgets.QLabel(label_text, self.body)
                label.setStyleSheet("color:#d8e8f9; font-size:20px; font-weight:600;")
                self.body_layout.addWidget(label)
                self.body_layout.addWidget(widget)

            btn_row = QtWidgets.QHBoxLayout()
            self.body_layout.addLayout(btn_row)

            save_btn = QtWidgets.QPushButton("SAVE SETTINGS")
            save_btn.clicked.connect(self.save_settings)
            btn_row.addWidget(save_btn)

            overlay_btn = QtWidgets.QPushButton("TOGGLE CURSOR OVERLAY")
            overlay_btn.clicked.connect(lambda: self.toggle_setting("overlay_enabled"))
            btn_row.addWidget(overlay_btn)

            mouse_btn = QtWidgets.QPushButton("TOGGLE MOUSE CONTROL")
            mouse_btn.clicked.connect(lambda: self.toggle_setting("mouse_control_enabled"))
            btn_row.addWidget(mouse_btn)

            for btn in (save_btn, overlay_btn, mouse_btn):
                btn.setMinimumHeight(62)
                btn.setStyleSheet("""
                    border: 2px solid #355173;
                    border-radius: 12px;
                    background: rgba(29, 43, 63, 235);
                    color: #eef8ff;
                    font-size: 18px;
                    font-weight: 700;
                    padding: 0 12px;
                """)

            self.body_layout.addWidget(self.status)

        def save_settings(self):
            global LOCK_DELAY
            SETTINGS["cursor_speed"] = float(self.speed_slider.value()) / 10.0
            SETTINGS["blink_sensitivity"] = float(self.blink_spin.value())
            LOCK_DELAY = float(self.lock_delay_spin.value())
            self.status.setText("Control settings saved.")

        def toggle_setting(self, key):
            SETTINGS[key] = not SETTINGS.get(key, True)
            state = "ON" if SETTINGS[key] else "OFF"
            self.status.setText(f"{key} is now {state}.")


    class FloatingControlBar(DraggableOverlayWidget):
        def __init__(self, panels):
            super().__init__(width=500, height=100)
            self.panels = panels
            self.voice_enabled = False

            root = QtWidgets.QVBoxLayout(self)
            root.setContentsMargins(0, 0, 0, 0)

            shell = QtWidgets.QFrame(self)
            shell.setObjectName("barShell")
            root.addWidget(shell)

            shell_layout = QtWidgets.QHBoxLayout(shell)
            shell_layout.setContentsMargins(14, 10, 14, 10)
            shell_layout.setSpacing(10)

            self.btn_mic = self.make_btn("🎤", self.toggle_voice)
            shell_layout.addWidget(self.btn_mic)

            shell_layout.addWidget(self.make_btn("⌨", lambda: self.toggle_panel("keyboard")))
            shell_layout.addWidget(self.make_btn("📷", lambda: self.toggle_panel("camera")))
            shell_layout.addWidget(self.make_btn("🚨", lambda: self.toggle_panel("emergency")))
            shell_layout.addWidget(self.make_btn("⚙", lambda: self.toggle_panel("control")))

            disabled = self.make_btn("📊", None)
            disabled.setEnabled(False)
            shell_layout.addWidget(disabled)

            self.status = QtWidgets.QLabel("Overlay ready.", shell)
            self.status.setObjectName("barStatus")
            shell_layout.addWidget(self.status, 1)

            self.setStyleSheet("""
                QFrame#barShell {
                    background-color: rgba(20, 20, 20, 230);
                    border: 2px solid #2f4b69;
                    border-radius: 48px;
                }
                QPushButton#barBtn {
                    width: 56px;
                    min-width: 56px;
                    max-width: 56px;
                    height: 56px;
                    border-radius: 28px;
                    background: rgba(17, 26, 38, 235);
                    border: 2px solid #365472;
                    color: #ffffff;
                    font-size: 24px;
                    font-weight: 700;
                }
                QPushButton#barBtn:hover {
                    border-color: #2dd4ff;
                }
                QPushButton#barBtn:disabled {
                    color: #8da2bb;
                }
                QLabel#barStatus {
                    color: #9fb6cf;
                    font-size: 17px;
                    padding-left: 8px;
                }
            """)

            self.set_fixed_position((SCREEN_W - self.width()) // 2, TOP_MARGIN)

        def make_btn(self, label, callback):
            btn = QtWidgets.QPushButton(label)
            btn.setObjectName("barBtn")
            if callback is not None:
                btn.clicked.connect(callback)
            return btn

        def toggle_panel(self, panel_name):
            panel = self.panels.get(panel_name)
            if panel is None:
                return

            is_visible = panel.isVisible()
            for p in self.panels.values():
                p.hide()

            if not is_visible:
                panel.show()
                panel.raise_()
                panel.activateWindow()

        def toggle_voice(self):
            self.voice_enabled = not self.voice_enabled
            if not self.voice_enabled:
                self.status.setText("Voice input idle.")
                return

            text, ok = QtWidgets.QInputDialog.getText(
                self,
                "Voice Command",
                "Enter voice command text:",
                QtWidgets.QLineEdit.Normal,
                ""
            )
            if not ok or not text.strip():
                self.voice_enabled = False
                self.status.setText("Voice input canceled.")
                return

            result = voice_executor.process_command(text.strip())
            if result.get("status") == "pending_confirmation":
                confirm = QtWidgets.QMessageBox.question(
                    self,
                    "Confirm Action",
                    result.get("description", "Confirm pending action?"),
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
                )
                if confirm == QtWidgets.QMessageBox.Yes:
                    result = voice_executor.confirm_pending()
                else:
                    result = voice_executor.cancel_pending()

            self.status.setText(result.get("message", result.get("status", "Voice processed.")))
            self.voice_enabled = False


    class GazeClickBridge(QtCore.QObject):
        """Dispatch blink clicks to the widget under gaze in the Qt main thread."""

        blink_click_requested = QtCore.pyqtSignal(int, int)

        def __init__(self):
            super().__init__()
            self.blink_sequence = 0
            self.blink_click_requested.connect(
                self._handle_blink_click,
                QtCore.Qt.QueuedConnection
            )

        @QtCore.pyqtSlot(int, int)
        def _handle_blink_click(self, x, y):
            self.blink_sequence += 1
            app = QtWidgets.QApplication.instance()
            if app is None:
                self._publish_debug([
                    f"Blink #{self.blink_sequence}",
                    "path: fallback-os (no QApplication)",
                ])
                self._fallback_os_click(x, y)
                return

            global_point, source = self._point_from_signal(x, y)
            raw_hit, hit_widget, cursor_overlay_bypassed = self._widget_at_gaze(app, global_point)
            target = self._resolve_click_target(hit_widget)

            mode = "unresolved"
            try:
                if target is None:
                    mode = "fallback-os (no target)"
                    self._fallback_os_click(global_point.x(), global_point.y())
                elif isinstance(target, QtWidgets.QAbstractButton):
                    target.click()
                    mode = "qt-button-click"
                else:
                    local_point = target.mapFromGlobal(global_point)
                    QtTest.QTest.mouseClick(target, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, local_point)
                    mode = "qt-mouse-click"
            except Exception as exc:
                mode = f"fallback-os ({type(exc).__name__})"
                self._fallback_os_click(global_point.x(), global_point.y())

            self._publish_debug([
                f"Blink #{self.blink_sequence}",
                f"cursor: {global_point.x()},{global_point.y()} ({source})",
                f"raw-hit: {self._widget_label(raw_hit)}",
                f"hit-after-bypass: {self._widget_label(hit_widget)}",
                f"target: {self._widget_label(target)}",
                f"cursor-overlay-bypassed: {'yes' if cursor_overlay_bypassed else 'no'}",
                f"path: {mode}",
            ])

        def _point_from_signal(self, x, y):
            # -1,-1 means "use real Qt cursor position now" (main-thread authoritative).
            if int(x) < 0 or int(y) < 0:
                point = QtGui.QCursor.pos()
                return QtCore.QPoint(int(point.x()), int(point.y())), "QtGui.QCursor"
            return QtCore.QPoint(int(x), int(y)), "signal-coordinates"

        def _belongs_to_overlay(self, widget):
            """Check if widget belongs to CursorOverlay or BlinkDebugOverlay."""
            if widget is None:
                return False
            current = widget
            while current is not None:
                if isinstance(current, (CursorOverlay, BlinkDebugOverlay)):
                    return True
                current = current.parentWidget()
            return False

        def _widget_at_gaze(self, app, global_point):
            raw_hit = app.widgetAt(global_point)

            # If the hit widget is NOT part of a non-interactive overlay,
            # return it directly — no bypass needed.
            if not self._belongs_to_overlay(raw_hit):
                return raw_hit, raw_hit, False

            # The cursor ring or debug HUD is on top of the target.
            # Temporarily hide ALL non-interactive overlays so we can
            # hit-test the real interactive widget underneath.
            overlay = cursor_overlay_widget
            debug_hud = blink_debug_overlay_widget

            hidden = []
            timer_stopped = False

            if overlay is not None:
                # Stop the 10ms update timer so processEvents doesn't re-show it
                if hasattr(overlay, 'timer') and overlay.timer.isActive():
                    overlay.timer.stop()
                    timer_stopped = True
                if overlay.isVisible():
                    overlay.hide()
                    hidden.append(overlay)

            if debug_hud is not None and debug_hud.isVisible():
                debug_hud.hide()
                hidden.append(debug_hud)

            if hidden:
                app.processEvents(QtCore.QEventLoop.AllEvents, 15)

            try:
                return raw_hit, app.widgetAt(global_point), True
            finally:
                for w in hidden:
                    w.show()
                    w.raise_()
                if timer_stopped and overlay is not None:
                    overlay.timer.start(10)

        def _resolve_click_target(self, widget):
            if widget is None:
                return None

            current = widget
            fallback = None
            while current is not None:
                if isinstance(current, (CursorOverlay, BlinkDebugOverlay)):
                    return None

                if not current.isVisible() or not current.isEnabled():
                    current = current.parentWidget()
                    continue

                if isinstance(current, QtWidgets.QAbstractButton):
                    return current
                if isinstance(
                    current,
                    (
                        QtWidgets.QAbstractSlider,
                        QtWidgets.QAbstractSpinBox,
                        QtWidgets.QLineEdit,
                        QtWidgets.QTextEdit,
                        QtWidgets.QPlainTextEdit,
                        QtWidgets.QComboBox,
                    ),
                ):
                    return current

                if fallback is None and current.focusPolicy() != QtCore.Qt.NoFocus:
                    fallback = current
                current = current.parentWidget()
            return fallback or widget

        def _fallback_os_click(self, x, y):
            overlay = cursor_overlay_widget
            debug_hud = blink_debug_overlay_widget

            hidden = []
            timer_stopped = False

            # Hide non-interactive overlays so OS click reaches the real target
            if overlay is not None:
                if hasattr(overlay, 'timer') and overlay.timer.isActive():
                    overlay.timer.stop()
                    timer_stopped = True
                if overlay.isVisible():
                    overlay.hide()
                    hidden.append(overlay)

            if debug_hud is not None and debug_hud.isVisible():
                debug_hud.hide()
                hidden.append(debug_hud)

            qt_app = QtWidgets.QApplication.instance()
            if hidden and qt_app:
                qt_app.processEvents(QtCore.QEventLoop.AllEvents, 15)
            # Give macOS window manager time to update the window stack
            time.sleep(0.05)

            try:
                pyautogui.click(x=int(x), y=int(y))
            except Exception:
                pass
            finally:
                for w in hidden:
                    if SETTINGS.get("overlay_enabled", True) or not isinstance(w, CursorOverlay):
                        w.show()
                        w.raise_()
                if timer_stopped and overlay is not None:
                    overlay.timer.start(10)

        def _widget_label(self, widget):
            if widget is None:
                return "None"

            class_name = widget.__class__.__name__
            object_name = ""
            try:
                object_name = widget.objectName() or "-"
            except Exception:
                object_name = "-"

            text_value = ""
            try:
                if hasattr(widget, "text"):
                    raw_text = widget.text()
                    text_value = str(raw_text).strip().replace("\n", " ")
            except Exception:
                text_value = ""

            if text_value and len(text_value) > 26:
                text_value = text_value[:26] + "..."

            if text_value:
                return f"{class_name}(name={object_name}, text={text_value})"
            return f"{class_name}(name={object_name})"

        def _publish_debug(self, lines):
            if not DEBUG_BLINK_HUD:
                return
            message = "\n".join(lines)
            hud = blink_debug_overlay_widget
            if hud is not None:
                hud.set_message(message)
            else:
                print("[BlinkDebug] " + message.replace("\n", " | "))


def dispatch_blink_click(x=None, y=None):
    """Route blink clicks to native overlay widgets when available."""
    if PYQT5_AVAILABLE and gaze_click_bridge is not None:
        if x is None or y is None:
            # Let Qt resolve the live cursor position in the UI thread.
            gaze_click_bridge.blink_click_requested.emit(-1, -1)
        else:
            gaze_click_bridge.blink_click_requested.emit(int(x), int(y))
        return

    if x is None or y is None:
        try:
            pos = pyautogui.position()
            x = int(pos.x)
            y = int(pos.y)
        except Exception:
            x, y = CENTER_X, CENTER_Y
    try:
        pyautogui.click(x=int(x), y=int(y))
    except Exception:
        pass


def run_overlay():
    """Run the cursor overlay in a separate thread with its own QApplication."""
    if not PYQT5_AVAILABLE:
        return
    qt_app = QtWidgets.QApplication([])
    overlay = CursorOverlay(radius=80)
    overlay.show()
    qt_app.exec_()


# --- MOUSE MOVER THREAD ---
def mouse_mover():
    """Continuously move mouse to target position (smoother than direct control in main loop)."""
    while True:
        if SETTINGS.get("mouse_control_enabled", True):
            with mouse_lock:
                x, y = mouse_target
            try:
                if not (math.isnan(x) or math.isnan(y)):
                    pyautogui.moveTo(x, y)
            except Exception:
                pass
        time.sleep(0.01)


# --- HELPERS ---
def landmark_to_np(landmark, w, h):
    """Convert MediaPipe landmark to numpy array with pixel coordinates."""
    return np.array([landmark.x * w, landmark.y * h, landmark.z * w])


def make_twilio_call():
    if not TWILIO_AVAILABLE:
        return
    try:
        client = Client(TWILIO_SID, TWILIO_AUTH)
        client.calls.create(
            twiml='<Response><Say>Emergency alert. User triggered SOS.</Say></Response>',
            to=SETTINGS["emergency_contact"],
            from_=TWILIO_PHONE
        )
    except:
        pass


def auto_send_whatsapp(number, message):
    msg_encoded = urllib.parse.quote(message)
    link = f"https://web.whatsapp.com/send?phone={number}&text={msg_encoded}"
    webbrowser.open(link)
    time.sleep(20)
    pyautogui.press('enter')
    time.sleep(1)
    pyautogui.press('enter')


def execute_type_external(text):
    time.sleep(5)
    pyautogui.write(text, interval=0.1)


def perform_action_internal(action, text=""):
    """Execute system/browser/emergency action from both web and native UI."""
    contact_num = SETTINGS["emergency_contact"]
    msg_body = "SOS! I need help. Sent via Intentix."

    if action == 'google':
        webbrowser.open(f"https://www.google.com/search?q={urllib.parse.quote(text)}")
    elif action == 'youtube':
        webbrowser.open(f"https://www.youtube.com/results?search_query={urllib.parse.quote(text)}")
    elif action == 'type_external':
        threading.Thread(target=execute_type_external, args=(text,), daemon=True).start()
        return {"status": "timer_started"}
    elif action == 'emergency_contact':
        threading.Thread(target=auto_send_whatsapp, args=(contact_num, msg_body), daemon=True).start()
    elif action == 'dial_contact':
        webbrowser.open(f"tel:{contact_num}")
        return {"status": "dialer_opened"}
    elif action == 'emergency_call':
        threading.Thread(target=make_twilio_call, daemon=True).start()
    elif action == 'emergency_police':
        webbrowser.open("tel:100")
    elif action == 'emergency_ambulance':
        webbrowser.open("tel:112")
    elif action == 'toggle_overlay':
        SETTINGS['overlay_enabled'] = not SETTINGS.get('overlay_enabled', True)
        return {"status": "toggled", "overlay_enabled": SETTINGS['overlay_enabled']}
    elif action == 'toggle_mouse':
        SETTINGS['mouse_control_enabled'] = not SETTINGS.get('mouse_control_enabled', True)
        return {"status": "toggled", "mouse_control_enabled": SETTINGS['mouse_control_enabled']}

    return {"status": "ok"}


def get_blink_ratio(landmarks, eye_indices):
    """Calculate eye aspect ratio for blink detection."""
    top = landmarks[eye_indices[1]]
    bottom = landmarks[eye_indices[3]]
    left = landmarks[eye_indices[0]]
    right = landmarks[eye_indices[2]]
    
    ver_dist = math.hypot(top.x - bottom.x, top.y - bottom.y)
    hor_dist = math.hypot(left.x - right.x, left.y - right.y)
    
    return ver_dist / hor_dist if hor_dist != 0 else 0


# --- MEDIAPIPE SETUP (Tasks API for 0.10.30+) ---
# Download the face landmarker model if not present
MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print(f"Downloading face landmarker model to {MODEL_PATH}...")
    import urllib.request
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download complete!")

# Create Face Landmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
face_landmarker = vision.FaceLandmarker.create_from_options(options)

print("Initializing Camera...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Camera 0 could not be opened. Trying 1...")
    cap = cv2.VideoCapture(1)


def gen_frames(stream_output=True):
    """Generate video frames with head-pose tracking (from MonitorTracking.py)."""
    global calibration_offset_yaw, calibration_offset_pitch, latest_preview_frame

    # Blink State
    blink_start_time = 0
    last_click_time = 0
    blink_active = False
    blink_freeze = False     # Freeze cursor during blink to prevent drift
    blink_cursor_pos = (CENTER_X, CENTER_Y)  # Pre-blink cursor position for click
    blink_count = 0          # Count blinks in window
    blink_timestamps = []    # Track blink times for 3-blink detection
    LEFT_EYE = [33, 159, 133, 145]

    print("Camera Loop Started with Head-Pose Tracking.")

    while True:
        success, frame = cap.read()
        if not success:
            time.sleep(0.1)
            continue

        h, w, _ = frame.shape
        frame = cv2.flip(frame, 1)  # Mirror for natural interaction
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to MediaPipe Image format for Tasks API
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = face_landmarker.detect(mp_image)

        if results.face_landmarks and len(results.face_landmarks) > 0:
            face_landmarks = results.face_landmarks[0]

            # --- HEAD-POSE TRACKING (from MonitorTracking.py) ---
            # Extract key points for orientation
            key_points = {}
            for name, idx in LANDMARKS.items():
                pt = landmark_to_np(face_landmarks[idx], w, h)
                key_points[name] = pt
                x, y = int(pt[0]), int(pt[1])
                
                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

            left = key_points["left"]
            right = key_points["right"]
            top = key_points["top"]
            bottom = key_points["bottom"]
            front = key_points["front"]

            # Compute oriented axes based on head geometry
            right_axis = (right - left)
            right_axis /= np.linalg.norm(right_axis)

            up_axis = (top - bottom)
            up_axis /= np.linalg.norm(up_axis)

            forward_axis = np.cross(right_axis, up_axis)
            forward_axis /= np.linalg.norm(forward_axis)
            forward_axis = -forward_axis  # Flip to face outward

            # Compute center of the head
            center = (left + right + top + bottom + front) / 5

            # Update smoothing buffers
            ray_origins.append(center)
            ray_directions.append(forward_axis)

            # Compute averaged ray direction
            avg_origin = np.mean(ray_origins, axis=0)
            avg_direction = np.mean(ray_directions, axis=0)
            avg_direction /= np.linalg.norm(avg_direction)

            # Reference forward direction
            reference_forward = np.array([0, 0, -1])

            # Horizontal (yaw) angle
            xz_proj = np.array([avg_direction[0], 0, avg_direction[2]])
            xz_proj /= np.linalg.norm(xz_proj)
            yaw_rad = math.acos(np.clip(np.dot(reference_forward, xz_proj), -1.0, 1.0))
            if avg_direction[0] < 0:
                yaw_rad = -yaw_rad

            # Vertical (pitch) angle
            yz_proj = np.array([0, avg_direction[1], avg_direction[2]])
            yz_proj /= np.linalg.norm(yz_proj)
            pitch_rad = math.acos(np.clip(np.dot(reference_forward, yz_proj), -1.0, 1.0))
            if avg_direction[1] > 0:
                pitch_rad = -pitch_rad

            # Convert to degrees
            yaw_deg = np.degrees(yaw_rad)
            pitch_deg = np.degrees(pitch_rad)

            # Normalize angles (from MonitorTracking.py)
            if yaw_deg < 0:
                yaw_deg = abs(yaw_deg)
            elif yaw_deg < 180:
                yaw_deg = 360 - yaw_deg

            if pitch_deg < 0:
                pitch_deg = 360 + pitch_deg

            raw_yaw_deg = yaw_deg
            raw_pitch_deg = pitch_deg

            # Apply calibration offsets
            with calibration_lock:
                yaw_deg += calibration_offset_yaw
                pitch_deg += calibration_offset_pitch

            # Map to screen coordinates
            screen_x = int(((yaw_deg - (180 - YAW_DEGREES)) / (2 * YAW_DEGREES)) * SCREEN_W)
            screen_y = int(((180 + PITCH_DEGREES - pitch_deg) / (2 * PITCH_DEGREES)) * SCREEN_H)

            # Apply axis inversion to correct camera mirroring
            # INVERT_X: flip horizontal so look LEFT = cursor LEFT
            # INVERT_Y: flip vertical so look UP = cursor UP
            if INVERT_X:
                screen_x = SCREEN_W - screen_x
            if INVERT_Y:
                screen_y = SCREEN_H - screen_y

            # Clamp to screen bounds
            screen_x = max(10, min(SCREEN_W - 10, screen_x))
            screen_y = max(10, min(SCREEN_H - 10, screen_y))

            # Apply EMA smoothing for accessible speed
            global prev_screen_x, prev_screen_y
            ema_alpha = 0.25  # Low alpha = slower, smoother cursor
            screen_x = int(prev_screen_x + ema_alpha * (screen_x - prev_screen_x))
            screen_y = int(prev_screen_y + ema_alpha * (screen_y - prev_screen_y))
            prev_screen_x = screen_x
            prev_screen_y = screen_y

            # Update mouse target
            if SETTINGS.get("mouse_control_enabled", True) and not blink_freeze:
                with mouse_lock:
                    mouse_target[0] = screen_x
                    mouse_target[1] = screen_y

            # Draw gaze direction ray on frame
            half_depth = 80
            ray_length = 2.5 * half_depth
            ray_end = avg_origin - avg_direction * ray_length
            cv2.line(frame, (int(avg_origin[0]), int(avg_origin[1])), 
                    (int(ray_end[0]), int(ray_end[1])), (15, 255, 0), 3)

            # --- BLINK DETECTION with FATIGUE MONITORING ---
            ratio = get_blink_ratio(face_landmarks, LEFT_EYE)
            current_time = time.time()
            
            # Use fatigue-adjusted sensitivity (reduced during fatigue)
            base_thresh = SETTINGS["blink_sensitivity"]
            thresh = fatigue_monitor.get_adjusted_sensitivity(base_thresh)

            if ratio < thresh:
                if not blink_active:
                    # Capture cursor position at blink start (before tracking disruption)
                    with mouse_lock:
                        blink_cursor_pos = (mouse_target[0], mouse_target[1])
                    blink_freeze = True  # Freeze cursor during blink
                blink_active = True
            else:
                if blink_active:
                    blink_freeze = False  # Unfreeze cursor
                    # Blink completed - record for fatigue monitoring
                    fatigue_monitor.record_blink()
                    if (current_time - last_click_time) > BLINK_COOLDOWN:
                        # Use pre-blink cursor position for accurate click targeting
                        dispatch_blink_click(blink_cursor_pos[0], blink_cursor_pos[1])
                        last_click_time = current_time
                    blink_active = False
            
            # Get fatigue status for UI display
            fatigue_status = fatigue_monitor.check_fatigue()
            #     # Eye is closed
            #     if blink_start_time == 0:
            #         blink_start_time = current_time

            #     blink_duration = current_time - blink_start_time

            #     # Register blink after minimum duration (and not already registered)
            #     if blink_duration > BLINK_DURATION_MIN and not blink_triggered:
            #         blink_triggered = True
            #         blink_timestamps.append(current_time)
                    
            #         # Remove old blinks outside the time window
            #         blink_timestamps = [t for t in blink_timestamps if current_time - t < BLINK_WINDOW]
                    
            #         # Check if we have 2 blinks within the window
            #         if len(blink_timestamps) >= BLINKS_TO_CLICK:
            #             if (current_time - last_click_time) > BLINK_COOLDOWN:
            #                 try:
            #                     pyautogui.click()
            #                     # Play click sound (macOS)
            #                     import subprocess
            #                     subprocess.Popen(['afplay', '/System/Library/Sounds/Tink.aiff'], 
            #                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            #                     last_click_time = current_time
            #                     blink_timestamps = []  # Reset after click
            #                 except:
            #                     pass

            #     cv2.circle(frame, (50, 50), 20, (0, 255, 0), -1)
            # else:
            #     blink_start_time = 0
            #     blink_triggered = False

            # Remove expired blinks from window
            blink_timestamps = [t for t in blink_timestamps if current_time - t < BLINK_WINDOW]
            
            # Show blink count feedback
            blink_count_display = len(blink_timestamps)
            cv2.putText(frame, f"Blinks: {blink_count_display}/2", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Display tracking info
            cv2.putText(frame, f"Yaw: {raw_yaw_deg:.1f} Pitch: {raw_pitch_deg:.1f}", 
                       (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "Blink 2x to click | 'c' to calibrate", 
                       (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        else:
            cv2.putText(frame, "FACE NOT DETECTED", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        with latest_preview_lock:
            latest_preview_frame = frame.copy()

        if stream_output:
            ret, buffer = cv2.imencode('.jpg', frame)
            if ret:
                yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        else:
            yield None


def tracking_loop():
    """Run gaze/blink tracking continuously for native overlay mode."""
    try:
        for _ in gen_frames(stream_output=False):
            pass
    except Exception as exc:
        print(f"[Tracking] Loop stopped: {exc}")


# --- ROUTES ---
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/calibrate', methods=['POST'])
def calibrate():
    """Calibrate the gaze tracking to center on current head position."""
    global calibration_offset_yaw, calibration_offset_pitch
    
    # Get current raw values from the tracking loop
    # For now, we set a flag that will be read in the next frame
    with calibration_lock:
        # Reset offsets - the next frame will recalibrate
        calibration_offset_yaw = 0
        calibration_offset_pitch = 0
    
    return jsonify({"status": "calibration_reset", "message": "Look at center of screen and press 'c' to calibrate"})


@app.route('/update_settings', methods=['POST'])
def update_settings():
    data = request.json
    if 'emergency_contact' in data:
        SETTINGS['emergency_contact'] = data['emergency_contact']
    if 'cursor_scope' in data:
        try:
            SETTINGS['cursor_scope'] = float(data['cursor_scope'])
        except:
            pass
    if 'blink_sensitivity' in data:
        try:
            SETTINGS['blink_sensitivity'] = float(data['blink_sensitivity'])
        except:
            pass
    if 'cursor_speed' in data:
        try:
            speed = float(data['cursor_speed'])
            SETTINGS['cursor_speed'] = max(0.3, min(1.5, speed))  # Clamp to valid range
        except:
            pass
    if 'overlay_enabled' in data:
        SETTINGS['overlay_enabled'] = bool(data['overlay_enabled'])
    if 'mouse_control_enabled' in data:
        SETTINGS['mouse_control_enabled'] = bool(data['mouse_control_enabled'])
    return jsonify({"status": "updated", "settings": SETTINGS})


@app.route('/perform_action', methods=['POST'])
def perform_action():
    data = request.json
    action = data.get('action')
    text = data.get('text', '')
    return jsonify(perform_action_internal(action, text))


# --- FATIGUE MONITORING ROUTES ---
@app.route('/fatigue_status')
def fatigue_status():
    """Get current fatigue monitoring status for UI polling."""
    status = fatigue_monitor.check_fatigue()
    return jsonify(status)


@app.route('/fatigue_stats')
def fatigue_stats():
    """Get fatigue monitoring statistics for tuning."""
    stats = fatigue_monitor.get_stats()
    return jsonify(stats)


# --- VOICE COMMAND ROUTES ---
@app.route('/voice_command', methods=['POST'])
def voice_command():
    """
    Process a voice command from the frontend.
    
    Expects JSON: {"text": "search hello on google"}
    Returns action status or pending confirmation request.
    """
    data = request.json
    text = data.get('text', '')
    
    if not text:
        return jsonify({'status': 'error', 'message': 'No command text provided'})
    
    result = voice_executor.process_command(text)
    return jsonify(result)


@app.route('/confirm_action', methods=['POST'])
def confirm_action():
    """Confirm the pending voice command action."""
    result = voice_executor.confirm_pending()
    return jsonify(result)


@app.route('/cancel_action', methods=['POST'])
def cancel_action():
    """Cancel the pending voice command action."""
    result = voice_executor.cancel_pending()
    return jsonify(result)


@app.route('/pending_action')
def pending_action():
    """Check if there's a pending action awaiting confirmation."""
    pending = voice_executor.get_pending()
    if pending:
        return jsonify({'has_pending': True, **pending})
    return jsonify({'has_pending': False})


# --- KEYBOARD LISTENER FOR CALIBRATION ---
def keyboard_listener():
    """Listen for keyboard input for calibration ('c' key)."""
    global calibration_offset_yaw, calibration_offset_pitch
    
    try:
        from pynput import keyboard
        from pynput.keyboard import Key
        
        def on_press(key):
            global calibration_offset_yaw, calibration_offset_pitch
            try:
                if hasattr(key, 'char') and key.char == 'c':
                    # Calibration will be handled in the next frame
                    # We need access to raw values, so we set a flag
                    print("[Calibration] Press detected - calibrating on next frame...")
            except AttributeError:
                pass
        
        listener = keyboard.Listener(on_press=on_press)
        listener.start()
        listener.join()
    except ImportError:
        print("WARNING: pynput not installed. Keyboard calibration disabled.")
        print("Install with: pip install pynput")


if __name__ == '__main__':
    # Start mouse mover thread
    threading.Thread(target=mouse_mover, daemon=True).start()
    
    # Start keyboard listener for calibration
    threading.Thread(target=keyboard_listener, daemon=True).start()
    
    # PyQt5 MUST run in the main thread on macOS
    if PYQT5_AVAILABLE:
        qt_app = QtWidgets.QApplication(sys.argv)
        qt_app.setQuitOnLastWindowClosed(False)
        gaze_click_bridge = GazeClickBridge()

        # Keep gaze/blink tracking running even without opening /video_feed in a browser.
        threading.Thread(target=tracking_loop, daemon=True).start()

        cursor_overlay_widget = CursorOverlay(radius=80)
        cursor_overlay_widget.show()

        if DEBUG_BLINK_HUD:
            blink_debug_overlay_widget = BlinkDebugOverlay()
            blink_debug_overlay_widget.set_message(
                "Blink debug active.\n"
                "Waiting for blink events...\n"
                "Fields will show raw hit, resolved target, and click path."
            )
            blink_debug_overlay_widget.show()

        keyboard_panel = KeyboardOverlayPanel()
        camera_panel = CameraOverlayPanel()
        emergency_panel = EmergencyOverlayPanel()
        control_panel = ControlOverlayPanel()

        floating_bar = FloatingControlBar({
            "keyboard": keyboard_panel,
            "camera": camera_panel,
            "emergency": emergency_panel,
            "control": control_panel,
        })
        floating_bar.show()

        print("[Overlay] Native floating overlay launched (always-on-top, frameless, transparent).")
        qt_app.exec_()
    else:
        # Enforce native architecture (no browser fallback).
        print("ERROR: PyQt5 is required for system-level overlay mode.")
        print("Install with: pip install PyQt5")
        sys.exit(1)
