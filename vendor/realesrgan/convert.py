#!/usr/bin/env python3
"""Rebuild realesr-general-x4v3.onnx from the PyTorch weights it came from.

    pip install numpy onnx onnxruntime
    curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
    python3 convert.py realesr-general-x4v3.pth realesr-general-x4v3.onnx

PyTorch is not needed. The .pth is a zip of raw float32 tensors plus a pickle that names them;
the pickle is read with a loader that refuses everything except tensors and dicts. The weights
are copied unchanged into the network they were trained in, SRVGGNetCompact (Real-ESRGAN,
realesrgan/archs/srvgg_arch.py): conv, PReLU, 32 x (conv, PReLU), conv, pixel shuffle x4, plus
the input enlarged x4 by nearest neighbour.
"""
import collections
import pickle
import sys
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def load_state(path):
    """{name: float32 array} from a PyTorch checkpoint, without PyTorch."""
    archive = zipfile.ZipFile(path)
    root = next(n for n in archive.namelist() if n.endswith("/data.pkl"))[:-len("data.pkl")]

    def rebuild(storage, offset, size, stride, *unused):
        return storage[offset:offset + int(np.prod(size))].reshape(size)

    class Loader(pickle.Unpickler):
        def find_class(self, module, name):
            allowed = {("collections", "OrderedDict"): collections.OrderedDict,
                       ("torch._utils", "_rebuild_tensor_v2"): rebuild,
                       ("torch", "FloatStorage"): "float32"}
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"refused {module}.{name}")
            return allowed[(module, name)]

        def persistent_load(self, pid):
            kind, dtype, key = pid[0], pid[1], pid[2]
            assert kind == "storage" and dtype == "float32", pid
            return np.frombuffer(archive.read(f"{root}data/{key}"), dtype="<f4")

    state = Loader(archive.open(root + "data.pkl")).load()
    return state.get("params_ema") or state.get("params") or state


src, dst = sys.argv[1], sys.argv[2]
state = load_state(src)
nodes, weights, x = [], [], "image"
convs = [k[:-len(".weight")] for k, v in state.items() if k.endswith(".weight") and v.ndim == 4]
for i, name in enumerate(convs):
    for part in ("weight", "bias"):
        weights.append(numpy_helper.from_array(np.ascontiguousarray(state[f"{name}.{part}"]), f"{name}.{part}"))
    nodes.append(helper.make_node("Conv", [x, f"{name}.weight", f"{name}.bias"], [f"conv{i}"], pads=[1, 1, 1, 1]))
    x = f"conv{i}"
    if i < len(convs) - 1:                              # the PReLU that follows: body.<n+1>.weight, one slope per channel
        slope = state[f"body.{int(name.split('.')[1]) + 1}.weight"]
        weights.append(numpy_helper.from_array(np.ascontiguousarray(slope.reshape(-1, 1, 1)), f"slope{i}"))
        nodes.append(helper.make_node("PRelu", [x, f"slope{i}"], [f"act{i}"]))
        x = f"act{i}"
assert len(convs) == 34 and state[convs[-1] + ".weight"].shape[0] == 3 * 4 * 4, "not realesr-general-x4v3"
nodes.append(helper.make_node("DepthToSpace", [x], ["detail"], blocksize=4, mode="CRD"))      # torch.nn.PixelShuffle
weights.append(numpy_helper.from_array(np.array([1, 1, 4, 4], np.float32), "x4"))
nodes.append(helper.make_node("Resize", ["image", "", "x4"], ["base"], mode="nearest",
                              coordinate_transformation_mode="asymmetric", nearest_mode="floor"))
nodes.append(helper.make_node("Add", ["detail", "base"], ["restored"]))

graph = helper.make_graph(
    nodes, "realesr-general-x4v3",
    [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, "height", "width"])],
    [helper.make_tensor_value_info("restored", TensorProto.FLOAT, [1, 3, "height4", "width4"])], weights)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8,
                          producer_name="image-framing-toolkit/vendor/realesrgan/convert.py")
model.doc_string = ("realesr-general-x4v3 (Real-ESRGAN, Xintao Wang et al.), weights from "
                    "github.com/xinntao/Real-ESRGAN release v0.2.5.0, BSD-3-Clause. Input and output RGB, 0..1.")
onnx.checker.check_model(model)
onnx.save(model, dst)
print(f"{dst}: {len(convs)} convolutions, {sum(v.size for v in state.values()):,} weights")
