FSRCNN_x2.onnx: a 2x super-resolution network (FSRCNN, Dong, Loy and Tang, ECCV 2016,
"Accelerating the Super-Resolution Convolutional Neural Network"). About 35 KB, 12,000 weights.

Weights: FSRCNN_x2.pb from https://github.com/Saafke/FSRCNN_Tensorflow (models/), by Xavier Weber,
made for OpenCV during Google Summer of Code 2019. Trained on T91, fine-tuned on General100.
Licence: Apache License 2.0, see LICENSE in this folder.

Changes from the original file: the container only. convert.py copies the weights unchanged from the
TensorFlow graph into ONNX (opset 13), with a channels-first input "y" (luma, 0..1, any size) and
output "y2x" (luma at twice the size). The script checks the two models against each other; they
agreed to 7.8e-07.

sha256 of the source FSRCNN_x2.pb: 366b33f0084c7b3f2bf6724f0a2c77bca94fcec9d7b6d72389d330073b380d5c

Used by upscale_2x() in crop_presets.py and by upscale.js.
