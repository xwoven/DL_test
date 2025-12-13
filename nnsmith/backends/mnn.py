import os
import shutil
import subprocess
import tempfile
from typing import List

import numpy as np
import MNN
from multipledispatch import dispatch

from nnsmith.abstract.dtype import DType
from nnsmith.backends import BackendFactory
from nnsmith.backends.factory import BackendCallable
from nnsmith.materialize.onnx import ONNXModel


class MNNBackend(BackendFactory):
    def __init__(self, target: str, optmax: bool, **kwargs):
        super().__init__(target, optmax, **kwargs)
        # PyPI MNN wheel does not expose backend enums; default CPU interpreter.
        if target != "cpu":
            raise ValueError("Current MNN Python wheel only exposes CPU; use backend.target=cpu.")

    @property
    def system_name(self) -> str:
        return "mnn"

    @property
    def version(self) -> str:
        return getattr(MNN, "__version__", "unknown")

    @property
    def import_libs(self) -> List[str]:
        return ["import MNN"]

    @classmethod
    def skip_dtypes(cls) -> List[DType]:
        # 当前 PyPI 版 MNN 在 Python API 下稳定支持 fp32；其他类型易报不支持或崩溃，全部跳过。
        return [dt for dt in DType if dt != DType.float32]

    @dispatch(ONNXModel)
    def make_backend(self, model: ONNXModel) -> BackendCallable:
        # Validate dtype: only float32 is supported reliably with the PyPI MNN wheel.
        for name, aten in model.input_like.items():
            if aten.dtype != DType.float32:
                raise RuntimeError(
                    f"MNN backend only supports float32; input `{name}` is {aten.dtype}. "
                    "Please rerun with mgen.dtype_choices='[f32]'."
                )
            if len(aten.shape) > 4:
                raise RuntimeError(
                    f"MNN backend does not support input rank > 4 (got {len(aten.shape)} for `{name}`). "
                    "This avoids crashes on ops like TrilinearInterp."
                )

        converter = shutil.which("MNNConvert")
        if converter is None:
            raise RuntimeError("MNNConvert not found in PATH; install MNN converter or add it to PATH.")

        # Use TemporaryDirectory for automatic cleanup
        with tempfile.TemporaryDirectory(prefix="nnsmith_mnn_") as workdir:
            onnx_path = os.path.join(workdir, "model.onnx")
            mnn_path = os.path.join(workdir, "model.mnn")

            with open(onnx_path, "wb") as f:
                f.write(model.native_model.SerializeToString())

            cmd = [
                converter,
                "-f", "ONNX",
                "--modelFile", onnx_path,
                "--MNNModel", mnn_path,
                "--bizCode", "NNsmith",
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
            except subprocess.CalledProcessError as e:
                log = (e.stdout or b"").decode("utf-8", errors="ignore") + (e.stderr or b"").decode(
                    "utf-8", errors="ignore"
                )
                raise RuntimeError(f"MNNConvert failed: {log}") from e

            interpreter = MNN.Interpreter(mnn_path)
            # Session config: default CPU; MNN Python wheel lacks backend selector in this build.
            session = interpreter.createSession()
            # Fetch ordered input/output names.
            input_names = list(model.input_like)
            output_names = list(model.output_like)

            def closure(inputs):
                # Write inputs into session.
                for name in input_names:
                    tensor = interpreter.getSessionInput(session, name)
                    arr = inputs[name].astype(np.float32, copy=False)
                    
                    # Resize if shape differs (MNN supports resize for dynamic dims).
                    if list(tensor.getShape()) != list(arr.shape):
                        interpreter.resizeTensor(tensor, arr.shape)
                    
                    # Use Tensor_DimensionType_Caffe as common layout for feed.
                    tensor.copyFrom(MNN.Tensor(arr, MNN.Tensor_DimensionType_Caffe))

                # Ensure session is resized every run to avoid "not resized" runtime errors on certain ops.
                interpreter.resizeSession(session)

                try:
                    interpreter.runSession(session)
                except Exception as e:
                    raise RuntimeError(f"MNN runSession failed: {e}") from e

                results = {}
                for name in output_names:
                    out = interpreter.getSessionOutput(session, name)
                    host = MNN.Tensor(out, MNN.Tensor_DimensionType_Caffe)
                    out.copyToHostTensor(host)
                    results[name] = np.array(host.getData())
                return results

            return closure
