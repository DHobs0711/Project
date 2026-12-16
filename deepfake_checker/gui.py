"""
Desktop window for the deepfake checker, built with PySide6 (Qt).

Drag an image or audio file onto the window, or click "Choose file...".
The check runs on a background thread, so the window never freezes, even
while the AI models download on the first run.

    python app.py
"""

import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QLabel,
                               QMainWindow, QPushButton, QVBoxLayout, QWidget)

from .audio_checker import AudioChecker
from .cli import SUPPORTED_EXTS, check_file
from .image_checker import IMAGE_EXTS, ImageChecker
from .likelihood import LIKELY_FAKE_FROM, LIKELY_REAL_BELOW, verdict

RED, AMBER, GREEN, GREY = "#c62828", "#b26a00", "#2e7d32", "#757575"

STYLE = """
#dropZone { border: 2px dashed #9e9e9e; border-radius: 12px; }
#dropZone[hover="true"] { border-color: palette(highlight); }
#heading { font-size: 22px; font-weight: 700; }
#percent { font-size: 56px; font-weight: 700; }
#verdict { font-size: 18px; font-weight: 600; }
#muted { color: #757575; }
"""


def verdict_colour(percent):
    """Red for likely fake, amber for unsure, green for likely real."""
    if percent >= LIKELY_FAKE_FROM:
        return RED
    if percent >= LIKELY_REAL_BELOW:
        return AMBER
    return GREEN


def is_supported(path):
    return Path(path).suffix.lower() in SUPPORTED_EXTS


class BackgroundChecker(QObject):
    """Runs checks on a background thread and reports back with signals."""

    result_ready = Signal(str, int, str, object)   # path, percent, title, detail lines
    error = Signal(str, str)                       # path, message

    def __init__(self):
        super().__init__()
        # Created once, so the AI models only load the first time.
        self._image_checker = ImageChecker()
        self._audio_checker = AudioChecker()
        self._lock = threading.Lock()

    def start(self, path):
        threading.Thread(target=self._run, args=(path,), daemon=True).start()

    def _run(self, path):
        with self._lock:
            try:
                percent, title, lines = check_file(
                    Path(path), self._image_checker, self._audio_checker
                )
            except ModuleNotFoundError as missing:
                self.error.emit(path, f"Missing library '{missing.name}'. Install the "
                                      f"requirements first: pip install -r requirements.txt")
            except Exception as problem:
                self.error.emit(path, str(problem))
            else:
                self.result_ready.emit(path, percent, title,
                                       [line.strip() for line in lines])


class DropArea(QFrame):
    """A dashed box you can drop a file onto. Shows a preview of images."""

    file_dropped = Signal(str)

    PROMPT = ("Drop an image or audio file here\n\n"
              "Images: JPG, PNG, WEBP, BMP, GIF, TIFF\n"
              "Audio: WAV, MP3, FLAC, OGG, M4A")

    def __init__(self):
        super().__init__()
        self.setObjectName("dropZone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(240)
        self.label = QLabel(self.PROMPT)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.label)

    def show_file(self, path):
        """Show a thumbnail for images, or the file name for audio."""
        pixmap = QPixmap(str(path)) if Path(path).suffix.lower() in IMAGE_EXTS else QPixmap()
        if pixmap.isNull():
            self.label.setText(f"Audio file\n\n{Path(path).name}")
        else:
            self.label.setPixmap(pixmap.scaled(
                460, 220, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    @staticmethod
    def first_supported(mime_data):
        """The first dropped file the checker can handle, or None."""
        if not mime_data.hasUrls():
            return None
        for url in mime_data.urls():
            path = url.toLocalFile()
            if path and is_supported(path):
                return path
        return None

    def _highlight(self, on):
        self.setProperty("hover", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event):
        if self.first_supported(event.mimeData()):
            event.acceptProposedAction()
            self._highlight(True)
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if self.first_supported(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self._highlight(False)

    def dropEvent(self, event):
        self._highlight(False)
        path = self.first_supported(event.mimeData())
        if path:
            event.acceptProposedAction()
            self.file_dropped.emit(path)


class MainWindow(QMainWindow):
    """The main window: drop zone, choose button and the result."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Deepfake Checker")
        self.resize(560, 780)
        self.setStyleSheet(STYLE)
        self.busy = False

        self.worker = BackgroundChecker()
        self.worker.result_ready.connect(self.show_result)
        self.worker.error.connect(self.show_error)

        heading = QLabel("Deepfake Checker")
        heading.setObjectName("heading")
        subtitle = self._muted("Checks images and audio for deepfakes and splicing.")

        self.drop_zone = DropArea()
        self.drop_zone.file_dropped.connect(self.check)
        self.choose_button = QPushButton("Choose file...")
        self.choose_button.clicked.connect(self.choose_file)

        self.file_label = self._muted("")
        self.percent_label = self._centred("-", "percent")
        self.verdict_label = self._centred("Drop a file to check it", "verdict")
        self.title_label = self._muted("")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.details_label = QLabel("")
        self.details_label.setWordWrap(True)
        self.details_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        note = self._muted("No detector is 100% reliable. Treat the result as one clue, not proof.")

        layout = QVBoxLayout()
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(10)
        for widget in (heading, subtitle, self.drop_zone, self.choose_button,
                       self.file_label, self.percent_label, self.verdict_label,
                       self.title_label, self.details_label):
            layout.addWidget(widget)
        layout.addStretch()
        layout.addWidget(note)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        self._paint(GREY)
        self.statusBar().showMessage("Ready")

    @staticmethod
    def _muted(text):
        label = QLabel(text)
        label.setObjectName("muted")
        label.setWordWrap(True)
        return label

    @staticmethod
    def _centred(text, name):
        label = QLabel(text)
        label.setObjectName(name)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return label

    def _paint(self, colour):
        for label in (self.percent_label, self.verdict_label):
            label.setStyleSheet(f"color: {colour};")

    def _set_busy(self, busy):
        self.busy = busy
        self.drop_zone.setEnabled(not busy)
        self.choose_button.setEnabled(not busy)
        self.setCursor(Qt.CursorShape.BusyCursor if busy else Qt.CursorShape.ArrowCursor)

    @Slot()
    def choose_file(self):
        patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTS))
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose an image or audio file", "",
            f"Images and audio ({patterns});;All files (*)",
        )
        if path:
            self.check(path)

    @Slot(str)
    def check(self, path):
        """Start checking a file in the background."""
        if self.busy:
            return
        if not is_supported(path):
            self.show_error(path, "That isn't a supported image or audio file.")
            return
        self._set_busy(True)
        self.drop_zone.show_file(path)
        self.file_label.setText(Path(path).name)
        self.percent_label.setText("...")
        self.verdict_label.setText("Checking...")
        self.title_label.setText("")
        self.details_label.setText("")
        self._paint(GREY)
        self.statusBar().showMessage(
            "Checking... The first check downloads the AI models, which can take a few minutes."
        )
        self.worker.start(path)

    @Slot(str, int, str, object)
    def show_result(self, path, percent, title, lines):
        self._set_busy(False)
        self.percent_label.setText(f"{percent}%")
        self.verdict_label.setText(verdict(percent))
        self.title_label.setText(title)
        self.details_label.setText("\n".join(lines))
        self._paint(verdict_colour(percent))
        self.statusBar().showMessage(f"Checked {Path(path).name}")

    @Slot(str, str)
    def show_error(self, path, message):
        self._set_busy(False)
        self.percent_label.setText("-")
        self.verdict_label.setText("Couldn't check this file")
        self.title_label.setText("")
        self.details_label.setText(message)
        self._paint(GREY)
        self.statusBar().showMessage("Something went wrong")


def main(argv=None):
    argv = sys.argv if argv is None else argv
    app = QApplication.instance() or QApplication(argv)
    window = MainWindow()
    window.show()
    if len(argv) > 1:
        window.check(argv[1])
    return app.exec()
