"""Live face + object recognition.

Usage:
    python -m edgecv.main                  # USB webcam
    python -m edgecv.main --picamera       # Raspberry Pi Camera Module
    python -m edgecv.main --no-faces       # objects only (faster)
Press q to quit.
"""
from __future__ import annotations

import argparse
import time

import cv2

from . import config
from .camera import Camera
from .faces import FaceRecognizer
from .objects import ObjectDetector

GREEN, CYAN = (176, 255, 61), (255, 201, 76)


def draw(frame, box, text, color):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, text, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--picamera", action="store_true")
    p.add_argument("--no-faces", action="store_true")
    p.add_argument("--object-every", type=int, default=2, help="Run object detection every N frames")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    objects = ObjectDetector(config.SSD_MODEL, config.SSD_LABELS, config.OBJECT_SCORE_THRESHOLD, args.threads)
    faces = None
    if not args.no_faces:
        faces = FaceRecognizer(config.YUNET_MODEL, config.SFACE_MODEL, config.FACE_MATCH_THRESHOLD)
        if config.FACE_DB.exists():
            faces.load_db(config.FACE_DB)
        else:
            print("No faces.npz found: faces will show as 'unknown'. Run python -m edgecv.enroll first.")

    cam = Camera(args.camera, use_picamera=args.picamera)
    last_objects, frame_no, fps, t_prev = [], 0, 0.0, time.perf_counter()
    try:
        while True:
            frame = cam.read()
            if frame is None:
                continue
            if frame_no % args.object_every == 0:
                last_objects = [d for d in objects.detect(frame) if not (faces and d.label == "person")]
            for d in last_objects:
                draw(frame, d.box, f"{d.label} {d.score:.2f}", CYAN)
            if faces:
                for f in faces.recognize(frame):
                    draw(frame, f.box, f"{f.name} {f.similarity:.2f}", GREEN)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev, frame_no = now, frame_no + 1
            cv2.putText(frame, f"{fps:.1f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2)
            cv2.imshow("Edge CV (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
