from typing import Dict, List, Optional, Tuple

import numpy as np
import mindspore as ms
from multipledispatch import dispatch

from nnsmith.backends.factory import BackendCallable, BackendFactory
from nnsmith.materialize.mindspore import (
    MSModel,
    np_dict_from_ms,
    ms_dict_from_np,
)
from nnsmith.abstract.dtype import DType

class MindSporeBackend(BackendFactory):
    def __init__(self, target, optmax, **kwargs):
        super().__init__(target, optmax, **kwargs)
        
        if target == "cuda":
            self.device = "GPU"
            self.device_id = None
        elif target == "cpu":
            self.device = "CPU"
            self.device_id = None
        else:
            raise ValueError(
                f"Unknown target `{target}`. Only `cpu` and `cuda` are supported."
            )

    @property
    def system_name(self) -> str:
        return "mindspore"

    @property
    def import_libs(self) -> List[str]:
        return ["import mindspore as ms"]

    @classmethod
    def skip_dtypes(cls) -> List[DType]:
        return [DType.float64, DType.uint64, DType.uint32, DType.uint16]

    @dispatch(MSModel)
    def make_backend(
        self,
        model: MSModel,
    ) -> BackendCallable:
        if self.device_id is not None:
            ms.set_device(self.device, self.device_id)
            # ms.set_context(mode=ms.context.GRAPH_MODE)  #静态图模式
            ms.set_context(mode=ms.PYNATIVE_MODE)   #动态图模式
        else:
            ms.set_device(self.device) 
            # ms.set_context(mode=ms.context.GRAPH_MODE)  #静态图模式
            ms.set_context(mode=ms.PYNATIVE_MODE)   #动态图模式
        compiled = model.concrete_net()

        def closure(inputs: Dict[str, ms.Tensor]) -> Dict[str, ms.Tensor]:
            if self.device_id is not None:
                ms.set_device(self.device, self.device_id)
                # ms.set_context(mode=ms.context.GRAPH_MODE)  #静态图模式  
                ms.set_context(mode=ms.PYNATIVE_MODE)   #动态图模式             
            else:
                ms.set_device(self.device)
                # ms.set_context(mode=ms.context.GRAPH_MODE)  #静态图模式
                ms.set_context(mode=ms.PYNATIVE_MODE)   #动态图模式
            result = np_dict_from_ms(compiled(**ms_dict_from_np(inputs)))
            return result

        return closure

    def emit_compile(
            self, opt_name: str, mod_name: str, inp_name: Optional[str] = None
    ) -> str:
        return f"{opt_name} = {mod_name}.construct"

    def emit_run(self, out_name: str, opt_name: str, inp_name: str) -> str:
        return f"""{out_name} = {opt_name}(**ms_dict_from_np({inp_name}))
{out_name} = np_dict_from_ms({out_name})"""

