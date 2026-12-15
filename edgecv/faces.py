"""Face detection (YuNet) and recognition (SFace embeddings + cosine matching)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FaceResult:
    name: str
    similarity: float
    box: tuple[int, int, int, int]


def best_match(embedding: np.ndarray, names: list[str], db: np.ndarray, threshold: float) -> tuple[str, float]:
    """Return (name, cosine similarity) of the closest enrolled face, or 'unknown'."""
    if len(db) == 0:
        return "unknown", 0.0
    e = embedding / np.linalg.norm(embedding)
    sims = (db / np.linalg.norm(db, axis=1, keepdims=True)) @ e
    i = int(np.argmax(sims))
    return (names[i], float(sims[i])) if sims[i] >= threshold else ("unknown", float(sims[i]))


class FaceRecognizer:
    def __init__(self, detector_path: Path, recognizer_path: Path, threshold: float):
        self.detector = cv2.FaceDetectorYN.create(str(detector_path), "", (320, 320), 0.8, 0.3, 50)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        self.threshold = threshold
        self.names: list[str] = []
        self.db = np.empty((0, 128), dtype=np.float32)

    def load_db(self, path: Path) -> None:
        data = np.load(path)
        self.names, self.db = list(data["names"]), data["embeddings"]

    def detect(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        return faces if faces is not None else np.empty((0, 15))

    def embed(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(frame, face_row)
        return self.recognizer.feature(aligned).flatten()

    def recognize(self, frame: np.ndarray) -> list[FaceResult]:
        results = []
        for row in self.detect(frame):
            name, sim = best_match(self.embed(frame, row), self.names, self.db, self.threshold)
            x, y, w, h = row[:4].astype(int)
            results.append(FaceResult(name, sim, (x, y, x + w, y + h)))
        return results
