"""Multi-object detection with a quantised SSD MobileNet TF Lite model."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def _make_interpreter(model_path: str, threads: int):
    try:
        from ai_edge_litert.interpreter import Interpreter  # Raspberry Pi / lightweight runtime
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter  # older runtime name
        except ImportError:
            import tensorflow as tf  # full TensorFlow fallback

            Interpreter = tf.lite.Interpreter
    return Interpreter(model_path=model_path, num_threads=threads)


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


def load_labels(path: Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines()]


def parse_ssd_output(boxes, classes, scores, count, labels, frame_w, frame_h, threshold) -> list[Detection]:
    """Convert raw SSD tensors (normalised ymin, xmin, ymax, xmax) into pixel Detections."""
    out = []
    for i in range(int(count)):
        if scores[i] < threshold:
            continue
        ymin, xmin, ymax, xmax = boxes[i]
        cls = int(classes[i]) + 1  # labelmap line 0 is the '???' background entry
        label = labels[cls] if cls < len(labels) else str(cls)
        box = (
            max(0, int(xmin * frame_w)), max(0, int(ymin * frame_h)),
            min(frame_w, int(xmax * frame_w)), min(frame_h, int(ymax * frame_h)),
        )
        out.append(Detection(label, float(scores[i]), box))
    return out


class ObjectDetector:
    def __init__(self, model_path: Path, labels_path: Path, threshold: float = 0.5, threads: int = 4):
        self.interpreter = _make_interpreter(str(model_path), threads)
        self.interpreter.allocate_tensors()
        inp = self.interpreter.get_input_details()[0]
        self.input_index = inp["index"]
        self.input_dtype = inp["dtype"]
        _, self.in_h, self.in_w, _ = inp["shape"]
        self.outputs = [d["index"] for d in self.interpreter.get_output_details()]
        self.labels = load_labels(labels_path)
        self.threshold = threshold

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (self.in_w, self.in_h)), cv2.COLOR_BGR2RGB)
        tensor = np.expand_dims(rgb, 0)
        if self.input_dtype == np.float32:
            tensor = (tensor.astype(np.float32) - 127.5) / 127.5
        self.interpreter.set_tensor(self.input_index, tensor.astype(self.input_dtype))
        self.interpreter.invoke()
        boxes, classes, scores, count = (self.interpreter.get_tensor(i)[0] for i in self.outputs[:4])
        return parse_ssd_output(boxes, classes, scores, count, self.labels, w, h, self.threshold)
