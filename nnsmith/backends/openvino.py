from typing import List

import numpy as np
import onnx
import openvino
from multipledispatch import dispatch
from openvino import Core

from nnsmith.backends import BackendFactory
from nnsmith.backends.factory import BackendCallable
from nnsmith.materialize.onnx import ONNXModel

_DEVICE_MAP = {
    "cpu": "CPU",
    "gpu": "GPU",
}


class OpenVINO(BackendFactory):
    def __init__(self, target: str, optmax: bool, **kwargs):
        super().__init__(target, optmax, **kwargs)
        if target not in _DEVICE_MAP:
            raise ValueError(f"Unknown target `{target}`. Only `cpu` and `gpu` are supported.")
        self.device = _DEVICE_MAP[target]
        self.core = Core()

    @property
    def system_name(self) -> str:
        return "openvino"

    @property
    def version(self) -> str:
        return ""

    @property
    def import_libs(self) -> List[str]:
        return ["from openvino import Core"]

    @dispatch(ONNXModel)
    def make_backend(self, model: ONNXModel) -> BackendCallable:
        # Serialize ONNX ModelProto to bytes for OpenVINO
        ov_model = self.core.read_model(model=model.native_model.SerializeToString())
        compiled = self.core.compile_model(ov_model, device_name=self.device)
        outputs = compiled.outputs
        input_names = [inp.get_any_name() for inp in compiled.inputs]
        
        # Get expected output names from ONNX model
        expected_output_names = set(out.name for out in model.native_model.graph.output)

        def closure(inputs):
            # Build feed dict with expected input names to avoid accidental mismatch
            feed = {name: inputs[name] for name in input_names if name in inputs}
            result = compiled(feed if feed else inputs)
            res = {}
            for out in outputs:
                # Find the name that matches the expected ONNX output
                out_names = out.get_names()
                found_name = None
                for name in out_names:
                    if name in expected_output_names:
                        found_name = name
                        break
                
                # Fallback logic if exact match not found (e.g. due to prefixing)
                if found_name is None:
                     for name in out_names:
                        # Try stripping leading slash
                        clean_name = name[1:] if name.startswith('/') else name
                        if clean_name in expected_output_names:
                            found_name = clean_name
                            break
                
                # If still not found, just use get_any_name() (legacy behavior, though risky)
                if found_name is None:
                    found_name = out.get_any_name()
                    if found_name.startswith('/'):
                        found_name = found_name[1:]

                res[found_name] = np.array(result[out])
            return res

        return closure
