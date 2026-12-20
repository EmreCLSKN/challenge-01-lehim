"""Ortam testi: TIDL derleyicisinin çalıştığını doğrulamak için küçük bir Conv-ReLU-Conv ONNX üretir (1x3x320x320)."""
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

rng = np.random.default_rng(0)
w1 = numpy_helper.from_array(rng.standard_normal((8, 3, 3, 3)).astype(np.float32) * 0.1, "w1")
w2 = numpy_helper.from_array(rng.standard_normal((8, 8, 3, 3)).astype(np.float32) * 0.1, "w2")
g = helper.make_graph(
    [helper.make_node("Conv", ["images", "w1"], ["c1"], pads=[1, 1, 1, 1], kernel_shape=[3, 3]),
     helper.make_node("Relu", ["c1"], ["r1"]),
     helper.make_node("Conv", ["r1", "w2"], ["out"], pads=[1, 1, 1, 1], kernel_shape=[3, 3])],
    "test", [helper.make_tensor_value_info("images", T.FLOAT, [1, 3, 320, 320])],
    [helper.make_tensor_value_info("out", T.FLOAT, [1, 8, 320, 320])], [w1, w2])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)])
m.ir_version = 8
onnx.save(m, sys.argv[1])
print("yazıldı:", sys.argv[1])
