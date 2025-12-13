from typing import List

import numpy as np
from multipledispatch import dispatch
from iree import compiler as ireec
from iree import runtime as ireert
import tempfile
import os
import tensorflow as tf

from nnsmith.backends.factory import BackendCallable, BackendFactory
from nnsmith.materialize.onnx import ONNXModel
from nnsmith.materialize.torch import TorchModel
from nnsmith.materialize.tensorflow import TFModel

_TARGET_BACKENDS = {
    "cpu": "llvm-cpu",
    "cuda": "cuda",
    "vulkan": "vulkan",
}

_TARGET_DRIVERS = {
    "cpu": "local-task",
    "cuda": "cuda",
    "vulkan": "vulkan",
}


class IREE(BackendFactory):
    def __init__(self, target: str = "cpu", optmax: bool = True, **kwargs):
        super().__init__(target, optmax, **kwargs)
        if target not in _TARGET_BACKENDS:
            raise ValueError(
                f"Unknown target `{target}`. Only {list(_TARGET_BACKENDS.keys())} are supported."
            )
        self.backend = _TARGET_BACKENDS[target]
        self.driver = _TARGET_DRIVERS[target]

    @property
    def system_name(self) -> str:
        return "iree"

    @property
    def version(self) -> str:
        def _ver(mod):
            return getattr(mod, "__version__", getattr(mod, "VERSION", "unknown"))

        return f"iree-compiler-{_ver(ireec)}-runtime-{_ver(ireert)}"

    @property
    def import_libs(self) -> List[str]:
        return ["from iree import compiler as ireec", "from iree import runtime as ireert"]



    @dispatch(TorchModel)
    def make_backend(self, model: TorchModel) -> BackendCallable:
        # Prefer StableHLO via torch-mlir to minimize conversions and use IREE's stablehlo front-end.
        try:
            import torch
            import torch_mlir
        except Exception as e:
            raise RuntimeError("torch-mlir is required for IREE StableHLO path from Torch") from e

        torch_net = model.torch_model
        torch_net.eval()

        # Build example inputs based on shapes/dtypes from materialized model
        input_names = list(model.input_like.keys())
        example_inputs = []
        for name in input_names:
            aten = model.input_like[name]
            dtype = aten.dtype.torch()
            example_inputs.append(torch.zeros(aten.shape, dtype=dtype))

        # Export to StableHLO using torch-mlir
        stablehlo_module = torch_mlir.compile(
            torch_net,
            example_inputs,
            output_type=torch_mlir.OutputType.STABLEHLO,
            use_tracing=True,
        )
        stablehlo_text = stablehlo_module.operation.get_asm(
            large_elements_limit=10,
            print_generic_op_form=False,
            enable_debug_info=False,
        )

        # Compile with IREE from StableHLO text
        flatbuffer = ireec.compile_str(
            stablehlo_text,
            input_type="stablehlo",
            target_backends=[self.backend],
        )

        device = ireert.get_device(self.driver)
        config = ireert.Config(device=device)
        vm_module = ireert.VmModule.from_flatbuffer(flatbuffer)
        ctx = ireert.SystemContext(config=config)
        ctx.add_vm_module(vm_module)

        entry = ctx.modules.module["main"]
        output_order = list(model.output_like.keys())

        def closure(inputs):
            feed = [ireert.asdevicearray(device, inputs[name]) for name in input_names]
            results = entry(*feed)
            if not isinstance(results, tuple):
                results = (results,)
            return {name: np.asarray(val, copy=False) for name, val in zip(output_order, results)}

        return closure

    @dispatch(TFModel)
    def make_backend(self, model: TFModel) -> BackendCallable:
        # Export TF model to TFLite flatbuffer using a proper ConcreteFunction.
        tf_model = model.native_model
        if isinstance(tf_model, str):
            loaded = tf.saved_model.load(tf_model)
        else:
            loaded = tf_model

        # Build concrete function from input specs derived from model.input_like
        input_specs = []
        for name, aten in model.input_like.items():
            # Use the TensorFlow dtype mapping provided by DType
            tf_dtype = aten.dtype.tensorflow()
            input_specs.append(tf.TensorSpec(shape=aten.shape, dtype=tf_dtype, name=name))

        if hasattr(loaded, "signatures") and "serving_default" in loaded.signatures:
            concrete_func = loaded.signatures["serving_default"]
        else:
            concrete_func = tf.function(loaded).get_concrete_function(*input_specs)

        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
        # Keep numerics stable; restrict to builtin ops first.
        converter.optimizations = []
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        tflite_model = converter.convert()

        # Compile with IREE from TFLite bytes
        flatbuffer = ireec.compile_str(
            tflite_model,
            input_type="tflite",
            target_backends=[self.backend],
        )

        device = ireert.get_device(self.driver)
        config = ireert.Config(device=device)
        vm_module = ireert.VmModule.from_flatbuffer(flatbuffer)
        ctx = ireert.SystemContext(config=config)
        ctx.add_vm_module(vm_module)

        entry = ctx.modules.module["main"]
        input_order = list(model.input_like.keys())
        output_order = list(model.output_like.keys())

        def closure(inputs):
            feed = [ireert.asdevicearray(device, inputs[name]) for name in input_order]
            results = entry(*feed)
            if not isinstance(results, tuple):
                results = (results,)
            return {name: np.asarray(val, copy=False) for name, val in zip(output_order, results)}

        return closure
