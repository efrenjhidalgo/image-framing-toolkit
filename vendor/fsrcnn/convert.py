#!/usr/bin/env python3
"""Rebuild FSRCNN_x2.onnx from the TensorFlow weights it came from.

    pip install tensorflow-cpu onnx onnxruntime numpy
    curl -LO https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x2.pb
    python3 convert.py FSRCNN_x2.pb FSRCNN_x2.onnx

The weights are copied unchanged; only the container changes. The script then runs both
models on random input and fails if they disagree.
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
from onnx import TensorProto, helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
graph_def = tf.compat.v1.GraphDef()
graph_def.ParseFromString(open(src, "rb").read())
const = {n.name: tf.make_ndarray(n.attr["value"].tensor) for n in graph_def.node if n.op == "Const"}

nodes, weights = [], []
x = "y"                                              # luma, 0..1, NCHW
for i in range(1, 9):                                # conv1..conv8; PReLU after all but the last
    kernel = const[f"f{i}"].transpose(3, 2, 0, 1)    # HWIO -> OIHW
    pad = kernel.shape[2] // 2                       # TensorFlow "SAME" for odd kernels
    weights.append(numpy_helper.from_array(np.ascontiguousarray(kernel), f"f{i}"))
    inputs = [x, f"f{i}"]
    if i < 8:
        weights.append(numpy_helper.from_array(const[f"b{i}"], f"b{i}"))
        inputs.append(f"b{i}")
    nodes.append(helper.make_node("Conv", inputs, [f"conv{i}"], pads=[pad] * 4))
    x = f"conv{i}"
    if i < 8:
        weights.append(numpy_helper.from_array(const[f"alpha{i}"].reshape(-1, 1, 1), f"alpha{i}"))
        nodes.append(helper.make_node("PRelu", [x, f"alpha{i}"], [f"act{i}"]))
        x = f"act{i}"
nodes.append(helper.make_node("DepthToSpace", [x], ["shuffled"], blocksize=2, mode="DCR"))
weights.append(numpy_helper.from_array(const["b8"].reshape(1, 1, 1, 1), "b8"))
nodes.append(helper.make_node("Add", ["shuffled", "b8"], ["y2x"]))

graph = helper.make_graph(
    nodes, "FSRCNN_x2",
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, "height", "width"])],
    [helper.make_tensor_value_info("y2x", TensorProto.FLOAT, [1, 1, "height2", "width2"])], weights)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8,
                          producer_name="image-framing-toolkit/vendor/fsrcnn/convert.py")
model.doc_string = "FSRCNN x2 (Dong et al. 2016), weights from github.com/Saafke/FSRCNN_Tensorflow, Apache-2.0."
onnx.checker.check_model(model)
onnx.save(model, dst)

# The two must agree.
sample = np.random.default_rng(0).random((1, 37, 53, 1), dtype=np.float32)
with tf.Graph().as_default() as g:
    tf.import_graph_def(graph_def, name="")
    with tf.compat.v1.Session(graph=g) as sess:
        want = sess.run("NCHW_output:0", {"IteratorGetNext:0": sample})
got = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"y": sample.transpose(0, 3, 1, 2)})[0]
diff = float(np.abs(want - got).max())
print(f"{dst}: output {got.shape}, max difference from the TensorFlow model {diff:.2e}")
sys.exit(0 if want.shape == got.shape and diff < 1e-4 else 1)
