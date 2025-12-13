import numpy as np
from openvino import Core, Model
from openvino import opset8 as ov

def build_model():
    input_a = ov.parameter(shape=[2], dtype=np.uint8, name="input_a")
    input_b = ov.parameter(shape=[24], dtype=np.uint8, name="input_b")
    concat = ov.concat([input_a, input_b], axis=0)
    reduce_axis = ov.constant(np.array([0], dtype=np.int64))
    reduce_max = ov.reduce_max(concat, reduce_axis, keep_dims=False)
    return Model([reduce_max], [input_a, input_b])

if __name__ == "__main__":
    core = Core()
    model = build_model()
    core.compile_model(model, device_name="CPU")
