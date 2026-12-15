"""Threaded camera capture so inference never waits on frame I/O."""
from __future__ import annotations

import threading

import cv2


class Camera:
    def __init__(self, source: int = 0, width: int = 640, height: int = 480, use_picamera: bool = False):
        self.frame = None
        self.running = True
        self.lock = threading.Lock()
        if use_picamera:
            from picamera2 import Picamera2

            self.picam = Picamera2()
            self.picam.configure(self.picam.create_preview_configuration(main={"size": (width, height), "format": "RGB888"}))
            self.picam.start()
            self.read_fn = lambda: (True, self.picam.capture_array())
        else:
            self.cap = cv2.VideoCapture(source)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open camera {source}")
            self.read_fn = self.cap.read
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while self.running:
            ok, frame = self.read_fn()
            if ok:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self) -> None:
        self.running = False
        self.thread.join(timeout=1)
        if hasattr(self, "cap"):
            self.cap.release()
        if hasattr(self, "picam"):
            self.picam.stop()
