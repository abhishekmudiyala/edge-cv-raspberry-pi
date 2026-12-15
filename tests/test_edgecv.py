import numpy as np

from edgecv.faces import best_match
from edgecv.objects import parse_ssd_output

LABELS = ["???", "person", "bicycle", "car"]


def test_parse_ssd_output_scales_and_filters():
    boxes = np.array([[0.1, 0.2, 0.5, 0.6], [0, 0, 1, 1]])
    classes = np.array([2, 0])  # car, person
    scores = np.array([0.9, 0.3])
    dets = parse_ssd_output(boxes, classes, scores, 2, LABELS, 640, 480, 0.5)
    assert len(dets) == 1
    assert dets[0].label == "car"
    assert dets[0].box == (128, 48, 384, 240)


def test_parse_ssd_output_clamps_boxes():
    dets = parse_ssd_output(np.array([[-0.1, -0.1, 1.2, 1.2]]), np.array([0]), np.array([0.8]), 1, LABELS, 100, 100, 0.5)
    assert dets[0].box == (0, 0, 100, 100)


def test_best_match_known_and_unknown():
    db = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    names = ["alice", "bob"]
    assert best_match(np.array([0.9, 0.1, 0]), names, db, 0.5)[0] == "alice"
    assert best_match(np.array([0, 0, 1.0]), names, db, 0.5)[0] == "unknown"
    assert best_match(np.array([1.0, 0, 0]), [], np.empty((0, 3)), 0.5) == ("unknown", 0.0)
