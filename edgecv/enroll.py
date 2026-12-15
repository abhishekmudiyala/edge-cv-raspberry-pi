"""Build the face database from known_faces/<person>/*.jpg.

Usage: python -m edgecv.enroll
"""
from __future__ import annotations

import cv2
import numpy as np

from . import config
from .faces import FaceRecognizer

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def main() -> None:
    rec = FaceRecognizer(config.YUNET_MODEL, config.SFACE_MODEL, config.FACE_MATCH_THRESHOLD)
    names, embeddings = [], []
    for person_dir in sorted(p for p in config.KNOWN_FACES_DIR.iterdir() if p.is_dir()):
        used = 0
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            img = cv2.imread(str(img_path))
            faces = rec.detect(img) if img is not None else []
            if len(faces) != 1:
                print(f"  skip {img_path.name}: found {len(faces)} faces (need exactly 1)")
                continue
            names.append(person_dir.name)
            embeddings.append(rec.embed(img, faces[0]))
            used += 1
        print(f"{person_dir.name}: {used} photos enrolled")

    if not embeddings:
        raise SystemExit("No faces enrolled. Add photos to known_faces/<name>/ first.")
    np.savez(config.FACE_DB, names=np.array(names), embeddings=np.array(embeddings, dtype=np.float32))
    print(f"Saved {len(names)} embeddings for {len(set(names))} people to {config.FACE_DB}")


if __name__ == "__main__":
    main()
