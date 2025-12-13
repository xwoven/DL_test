
import numpy as np
from openvino import Core, Model
from openvino import opset8 as ov

def build_model():
    # Fix: Change the first dimension from 52 to 1 so it can be broadcast to 2
    # Original [52, 1, 33, 1] cannot be broadcast to [2, 52, 33, 1]
    input_shape = [1, 1, 33, 1]
    param = ov.parameter(shape=input_shape, dtype=np.int64, name="input_tensor")
    
    target_shape_val = np.array([2, 52, 33, 1], dtype=np.int64)
    target_shape = ov.constant(target_shape_val)
    
    broadcast_node = ov.broadcast(param, target_shape, broadcast_spec="NUMPY")
    
    return Model([broadcast_node], [param])

if __name__ == "__main__":

    core = Core()
    model = build_model()
    print("Model built successfully. Compiling...")
    core.compile_model(model, device_name="CPU")

