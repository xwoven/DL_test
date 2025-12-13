import numpy as np
from openvino import Core, Model
from openvino import opset8 as ov

def build_model():
    inp = ov.parameter(shape=(4, 2), dtype=np.float32)
    # 可选：concat
    # x = ov.concat([inp, inp], axis=0)
    x = inp
    axis = ov.constant(np.array([0], dtype=np.int64))
    lengths = ov.constant(np.array([2, 2], dtype=np.int64))
    split = ov.variadic_split(x, axis, lengths)
    out = ov.convert(split.output(0), destination_type="boolean")
    return Model([out], [inp])

core = Core()
model = build_model()
core.compile_model(model, device_name="CPU")