#!/bin/sh
# Download the two networks, check them and convert them to models/*.flm.
# Needs python3 with numpy and onnx (only here, never at run time).
set -eu
cd "$(dirname "$0")/.."
base=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
mkdir -p models
get() {
    [ -f "models/$2" ] || curl -fL --retry 3 -o "models/$2" "$base/$1/$2"
    echo "$3  models/$2" | sha256sum -c -
}
get face_detection_yunet face_detection_yunet_2023mar.onnx 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
get face_recognition_sface face_recognition_sface_2021dec.onnx 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79
python3 tools/convert.py yunet models/face_detection_yunet_2023mar.onnx models/yunet.flm
python3 tools/convert.py sface models/face_recognition_sface_2021dec.onnx models/sface.flm
