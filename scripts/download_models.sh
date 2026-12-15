#!/usr/bin/env bash
# Download the pretrained models into models/
set -euo pipefail
cd "$(dirname "$0")/../models"

echo "SSD MobileNet v1 (COCO, quantised TF Lite)..."
curl -sSL -o ssd.zip https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
unzip -o -q ssd.zip && rm ssd.zip
mv -f detect.tflite ssd_mobilenet_v1.tflite
mv -f labelmap.txt coco_labels.txt

echo "YuNet face detector + SFace face recogniser (OpenCV Zoo)..."
curl -sSL -o face_detection_yunet.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -sSL -o face_recognition_sface.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx

ls -lh
