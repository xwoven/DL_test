
import numpy as np
from openvino import Core, Model
from openvino import opset8 as ov

def build_model():
    input_0 = ov.parameter(shape=[59, 15, 1, 42], dtype=np.float16, name="input_0")
    input_3 = ov.parameter(shape=[1, 15, 1, 42], dtype=np.float16, name="input_3")
    input_6 = ov.parameter(shape=[], dtype=np.float16, name="input_6")
    min_7 = ov.minimum(input_0, input_6)
    concat_5 = ov.concat([input_3, min_7], axis=0)
    clip_1 = ov.clamp(concat_5, min_value=0.0, max_value=1.0)
    reduce_axis = ov.constant(np.array([0], dtype=np.int64))
    reduce_max_2 = ov.reduce_max(concat_5, reduce_axis, keep_dims=False)
    min_4 = ov.minimum(clip_1, reduce_max_2)
    return Model([min_4], [input_0, input_3, input_6])

if __name__ == "__main__":
    core = Core()
    model = build_model()
    core.compile_model(model, device_name="CPU")
