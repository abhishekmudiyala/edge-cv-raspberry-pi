# Real-Time Edge Computer Vision on Raspberry Pi

Live face recognition and multi-object detection running entirely on a Raspberry Pi, with no cloud calls.

> **About this repo:** this is a clean rebuild of my MEng project (University of Limerick, Aug – Nov 2024) as a readable reference implementation using current OpenCV and TF Lite models. The original reached about 92% accuracy on a separate evaluation set; `python -m edgecv.evaluate` reproduces that kind of measurement for your own enrolled faces.

## What it does
- **Object detection:** a quantised SSD MobileNet v1 (COCO, 80 classes) running on the TF Lite runtime
- **Face recognition:** YuNet finds faces, SFace turns each face into a 128-d embedding, and cosine similarity matches it against enrolled people (or labels it `unknown`)
- **Built for the Pi:** threaded camera capture, object detection on every Nth frame, multi-threaded TF Lite, an on-screen FPS counter and Pi Camera Module support

## Pipeline
```
camera thread ──► frame ──► SSD MobileNet (TF Lite) ──► object boxes ─┐
                        └─► YuNet face detector ──► SFace embedding ──┴─► overlay + FPS
                                                   └─► cosine match vs. faces.npz
```

## Project structure
```
edgecv/
  objects.py   # TF Lite SSD detector + output parsing
  faces.py     # YuNet detection, SFace embeddings, matching
  camera.py    # threaded USB / Pi Camera capture
  enroll.py    # build faces.npz from known_faces/
  evaluate.py  # accuracy on a held-out labelled photo set
  main.py      # live app
scripts/download_models.sh
tests/
```

## Quick start (Raspberry Pi 4/5 with 64-bit Raspberry Pi OS, or any laptop)
```bash
python -m venv --system-site-packages .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/download_models.sh

# Enrol people: put 3–5 photos each in known_faces/<name>/
python -m edgecv.enroll

python -m edgecv.main              # USB webcam
python -m edgecv.main --picamera   # Pi Camera Module
```

### Measure accuracy
Put *different* photos of the enrolled people in `eval_faces/<name>/`, plus non-enrolled people in `eval_faces/unknown/`, then:
```bash
python -m edgecv.evaluate eval_faces
```

### Tests
`pytest` runs the detection-parsing and face-matching tests, with no camera or models needed.

## Performance tips
- Use `--object-every 3` or `--no-faces` to raise FPS on a Pi 4.
- Lower the camera resolution in `camera.py` if you need more speed.
- Enrol each person with photos in different lighting for better matching.

## Tech
Python · OpenCV (YuNet, SFace) · TensorFlow Lite · SSD MobileNet · NumPy · Raspberry Pi · picamera2

## Author
Abhishek Reddy Mudiyala · [Portfolio](https://abhishekmudiyala.github.io/abhishek.rm.github.io/) · [LinkedIn](https://www.linkedin.com/in/abhishek-reddy-mudiyala)

