# filepath: /home/nanchang/XW/ms_test/nnsmith/materialize/mindspore/msnet.py
from dataclasses import dataclass
from typing import Callable, Dict, List, cast

import mindspore as ms  
import mindspore.nn as nn
import mindspore.context as context
context.set_context(mode=context.PYNATIVE_MODE)

from nnsmith.abstract.dtype import DType
from nnsmith.abstract.op import AbsOpBase, Input, Constant
from nnsmith.error import SanityCheck
from nnsmith.gir import GraphIR
# from nnsmith.logging import Ms_LOG    #适配mindspore
from nnsmith.materialize.mindspore.forward import forward_fn 



@dataclass
class Instr:
    fwd_fn: Callable
    inp_keys: List[str]
    out_keys: List[str]

def executing_eagerly(net: "MSNet"):
    """检查当前是否在PyNative（类似TF的eager）模式下执行"""
    return net.is_py_native

class MSNet(nn.Cell):
    """A MindSpore network whose computation is defined by a GraphIR."""

    DTYPE_MAP = {
        DType.float16: ms.float16,
        DType.float32: ms.float32,
        DType.float64: ms.float64,
        DType.uint8: ms.uint8,
        DType.uint16: ms.uint16,
        DType.uint32: ms.uint32,
        DType.uint64: ms.uint64,
        DType.int8: ms.int8,
        DType.int16: ms.int16,
        DType.int32: ms.int32,
        DType.int64: ms.int64,
        DType.complex64: ms.complex64,
        DType.complex128: ms.complex128,
        DType.bool: ms.bool_,
    }

    def __init__(self, ir: GraphIR) -> None:
        """Build a MindSpore model from GraphIR
        Args:
            ir (GraphIR): minimal information for constructing a concrete graph.
        """
        super().__init__()
        self.ir: GraphIR = ir
        self.mlist: List[Callable] = []
        self.instructions: List[Instr] = []
        self.special_op: Dict[int, nn.Cell] = {}
        self.input_name_map: Dict[int, str] = {}
        self.constant_record: List[str] = []
        self.is_py_native = ms.context.get_context("mode") == ms.context.PYNATIVE_MODE  

        for inst in self.ir.insts:
            if not isinstance(inst.iexpr.op, Input):
                op = cast(AbsOpBase, inst.iexpr.op)
                fwd_fn = forward_fn(op)
                SanityCheck.true(fwd_fn is not None, f"Bad impl for {inst.iexpr.op}")
                if isinstance(fwd_fn, nn.Cell):
                    self.mlist.append(fwd_fn)  # Add nn.Cell to track its parameters
                instruction_index = len(self.instructions)
                self.instructions.append(Instr(fwd_fn, inst.iexpr.args, inst.retvals()))

                if "op_index" in inst.iexpr.op.extra_attrs:
                    self.special_op[inst.iexpr.op.extra_attrs["op_index"]] = instruction_index
                    if isinstance(op, Constant):
                        self.constant_record.append(inst.iexpr.op.extra_attrs["op_index"])

            else:
                if "op_index" in inst.iexpr.op.extra_attrs:
                    op_index = inst.iexpr.op.extra_attrs["op_index"]
                    assert len(inst.retvals()) == 1
                    self.input_name_map[op_index] = inst.retvals()[0]
    
    def construct(self, *args, **kwargs) -> Dict[str, ms.Tensor]:
        """MindSpore模型构造方法，用于图编译
        
        传入的参数可以是位置参数或关键字参数，但必须只传递一种类型给_forward
        """
        # 判断使用哪种参数形式
        if args and kwargs:
            raise ValueError("使用位置参数或关键字参数，不能同时使用")
        elif args:
            return self._forward(*args)
        elif kwargs:
            return self._forward(**kwargs)
        else:
            # 处理两种参数都为空的情况
            # 这里可以根据实际情况返回一个默认值或空结果
            return self._forward()

    def call_by_dict(self, x: Dict[str, ms.Tensor]) -> Dict[str, ms.Tensor]:
        return self._forward(**x)

    def _forward(self, *args, **kwargs) -> Dict[str, ms.Tensor]:
        key2tensor: Dict[str, ms.Tensor] = {}
        
        input_vars = self.ir.input_var()
        if len(input_vars) == 0:
            # 网络不需要输入
            pass
        elif len(args) == len(input_vars):
            # 使用位置参数
            for i, key in enumerate(input_vars):
                key2tensor[key] = args[i]
        elif len(kwargs) == len(input_vars):
            # 使用关键字参数
            for i, key in enumerate(input_vars):
                key2tensor[key] = kwargs[key]
        elif not args and not kwargs:
            # 没有提供参数但网络需要输入，生成默认输入
            for key in input_vars:
                tensor_shape = self.ir.vars[key].shape
                dtype = self.DTYPE_MAP[self.ir.vars[key].dtype]  # 使用静态映射
                key2tensor[key] = ms.ops.zeros(tensor_shape, dtype)

        else:
            raise ValueError("Use either args or kwargs only")

        for instr in self.instructions:
            # get inputs
            inp_tensors = [key2tensor[key] for key in instr.inp_keys]

            # forward
            out_tensors = instr.fwd_fn(*[ms.Tensor(x) if not isinstance(x, ms.Tensor) else x for x in inp_tensors])

            if isinstance(out_tensors, ms.Tensor):
                out_tensors = [out_tensors]
            if isinstance(out_tensors, tuple):
                out_tensors = list(out_tensors)

            # store outputs
            for i_out, out_key in enumerate(instr.out_keys):
                key2tensor[out_key] = out_tensors[i_out]

        return {k: key2tensor[k] for k in self.ir.leaf_var()}