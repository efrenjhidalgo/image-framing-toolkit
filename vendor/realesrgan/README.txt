realesr-general-x4v3.onnx: a 4x restoration network. It removes blur, sensor noise and JPEG
artefacts and redraws edges and texture at four times the size. About 4.9 MB, 1.2 million weights,
32-bit floats (not quantised: it is already well under the size where that would matter).

Model: realesr-general-x4v3 from Real-ESRGAN, by Xintao Wang, Liangbin Xie, Chao Dong and Ying Shan
("Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data", ICCVW 2021).
Architecture: SRVGGNetCompact, 64 features, 32 body convolutions, PReLU, pixel shuffle x4.
Weights: https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
Licence: BSD 3-Clause, see LICENSE in this folder.

Changes from the original file: the container only. convert.py reads the weights out of the
PyTorch checkpoint (without PyTorch) and writes them unchanged into an ONNX graph (opset 13) with
input "image" and output "restored", both RGB, channels first, 0..1, any size.
The ONNX file was not compared number for number against PyTorch, which could not be installed
where the conversion ran. It was checked by its results: a blurred, noisy, JPEG-compressed portrait
comes out clean and sharp, and ONNX Runtime gives the same pixels natively and in WebAssembly.

sha256 of the source realesr-general-x4v3.pth:
8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292

This is a generative model. At full strength it can change a face: eyes, teeth and skin are
redrawn, not recovered. The toolkit mixes its output with a plain resize for that reason.

Used by restore_4x() in crop_presets.py and by upscale.js.
