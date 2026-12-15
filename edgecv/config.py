from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

SSD_MODEL = MODELS / "ssd_mobilenet_v1.tflite"
SSD_LABELS = MODELS / "coco_labels.txt"
YUNET_MODEL = MODELS / "face_detection_yunet.onnx"
SFACE_MODEL = MODELS / "face_recognition_sface.onnx"

KNOWN_FACES_DIR = ROOT / "known_faces"
FACE_DB = ROOT / "faces.npz"

# SFace cosine similarity threshold recommended by OpenCV Zoo
FACE_MATCH_THRESHOLD = 0.363
OBJECT_SCORE_THRESHOLD = 0.5
