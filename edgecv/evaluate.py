"""Measure face recognition accuracy on a held-out set of labelled photos.

Lay out test photos like known_faces/ (one folder per person) but use
DIFFERENT photos from the ones you enrolled. Folders named 'unknown'
should contain people who are not enrolled.

Usage: python -m edgecv.evaluate path/to/eval_faces
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2

from . import config
from .enroll import IMAGE_EXTS
from .faces import FaceRecognizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("eval_dir", type=Path)
    args = p.parse_args()

    rec = FaceRecognizer(config.YUNET_MODEL, config.SFACE_MODEL, config.FACE_MATCH_THRESHOLD)
    rec.load_db(config.FACE_DB)
    stats = Counter()
    for person_dir in sorted(d for d in args.eval_dir.iterdir() if d.is_dir()):
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            img = cv2.imread(str(img_path))
            results = rec.recognize(img) if img is not None else []
            if len(results) != 1:
                stats["skipped"] += 1
                continue
            stats["total"] += 1
            stats["correct"] += results[0].name == person_dir.name

    if not stats["total"]:
        raise SystemExit("No usable photos found.")
    print(f"Accuracy: {stats['correct'] / stats['total']:.1%} on {stats['total']} photos "
          f"({stats['skipped']} skipped: not exactly one face)")


if __name__ == "__main__":
    main()
