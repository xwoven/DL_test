# [Bug]: Compilation Crash in `ReplaceConcatReduceByMin` Optimization Pass

## Summary
OpenVINO crashes during model compilation when a `Concat` operation (joining inputs of different shapes) is followed by a `ReduceMin` along the concatenation axis. The optimizer pass `ReplaceConcatReducByMin` incorrectly transforms the graph into an element-wise `Minimum` operation between inputs of incompatible shapes, causing a shape inference failure.

## Environment
- **OpenVINO Version**: 2025.4.0
- **OS**: Linux (Ubuntu 22.04)
- **Installation Method**: pip / conda
- **Device**: CPU

## Reproduction Steps
Run the following Python script:

```python
import numpy as np
from openvino import Core, Model
from openvino import opset8 as ov

def build_model():
    # 1. Create two 1D tensors with DIFFERENT shapes
    # Input A: [2]
    input_a = ov.parameter(shape=[2], dtype=np.uint8, name="input_a")
    
    # Input B: [24]
    input_b = ov.parameter(shape=[24], dtype=np.uint8, name="input_b")
    
    # 2. Concat them along axis 0: [2] + [24] -> [26]
    # This is a valid operation.
    concat = ov.concat([input_a, input_b], axis=0)
    
    # 3. ReduceMax along the concatenation axis (axis=0)
    # Logically: max(concat(a, b)) should be equivalent to max(max(a), max(b))
    reduce_axis = ov.constant(np.array([0], dtype=np.int64))
    reduce_max = ov.reduce_max(concat, reduce_axis, keep_dims=False)
    
    return Model([reduce_max], [input_a, input_b])

core = Core()
model = build_model()

print("Compiling model...")
# This triggers the crash
core.compile_model(model, device_name="CPU")
```

## Actual Behavior (Error Log)
The compilation fails with a `RuntimeError` during the graph rewrite pass:

```text
RuntimeError: Exception from src/inference/src/cpp/core.cpp:114:
Exception from src/inference/src/dev/plugin.cpp:53:
Exception from src/core/src/pass/graph_rewrite.cpp:298:
[ReplaceConcatReduceByMinOrMax] END: node: opset1::ReduceMax ... CALLBACK HAS THROWN: 
Check 'TRShape::broadcast_merge_into(output_shape, input_shapes[1], autob)' failed at src/core/shape_inference/include/eltwise_shape_inference.hpp:26:
While validating node 'opset1::Maximum ...':
Argument shapes are inconsistent.
```

## Analysis
The error occurs in the `ReplaceConcatReduceByMinOrMax` transformation pass.
1.  The optimizer identifies the pattern `ReduceMax(Concat(A, B), axis)`.
2.  It attempts to optimize this. The correct optimization should be `Maximum(ReduceMax(A), ReduceMax(B))`.
3.  However, the error log shows it is validating `opset1::Maximum(A, B)`.
4.  Since `A` has shape `[2]` and `B` has shape `[24]`, they cannot be broadcasted together for an element-wise Maximum operation.
5.  The optimizer seems to be missing the intermediate `ReduceMax` step on the individual inputs before combining them.
