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

'''
    # ## bug title
    # [Bug]: VariadicSplit compile_model fails with "Default output not supported" on CPU

    # ## openvino verison
    # 2025.4.0-20398-7a975177ff4-releases/2025/4 (Python API)

    # ## OS verison
    # Ubuntu 22.04.3 LTS, kernel 6.5.0-18-generic x86_64

    # ## device used for inference
    # CPU

    # ## Framework
    # OpenVINO Python API (opset8)


    # ## Model Used
    # Minimal synthetic graph: Parameter(shape=[4,2], f32) -> VariadicSplit(axis=0, lengths=[2,2]) -> Convert(to=bool)

    # ## Issue description
    # Compiling the minimal graph on CPU raises "Default output not supported" during validation of VariadicSplit, even though axis and split lengths match the input shape.


    # ## Step-by-step reproduction
    # 1. Install OpenVINO 2025.4.0 Python package .
    # 2. Use the existing `01-bug_crash.py` in this repo (builds the minimal model above).
    # 3. Run `python ./01-bug_crash.py`.
    # 4. Observe compile failure on CPU.

    # ## Relevant log output
    # ```
    # Traceback (most recent call last):
    # 	File "/home/nanchang/xw/ms_test/./test.py", line 18, in <module>
    # 		core.compile_model(model, device_name="CPU")
    # 	File "/home/nanchang/anaconda3/envs/polyjuice/lib/python3.10/site-packages/openvino/_ov_api.py", line 610, in compile_model
    # 		super().compile_model(model, device_name, {} if config is None else config),
    # RuntimeError: Exception from src/inference/src/cpp/core.cpp:114:
    # Exception from src/inference/src/dev/plugin.cpp:53:
    # Check 'false' failed at src/core/src/node.cpp:150:
    # While validating node 'opset1::VariadicSplit VariadicSplit_4 (opset1::Parameter Parameter_1[0]:f32[4,2], opset1::Constant Constant_2[0]:i32[1], opset1::Constant Constant_3[0]:i32[2]) -> (f32[2,2], f32[2,2])' with friendly_name 'VariadicSplit_4':
    # Default output not supported
    # ```
'''