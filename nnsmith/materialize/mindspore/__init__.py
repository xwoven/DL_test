from __future__ import annotations

import logging
import os
import pickle
from abc import ABC
from os import PathLike
from typing import Callable, Dict, List, Type, Optional
from unittest import result

# 设置MindSpore日志级别为ERROR（屏蔽INFO/WARNING）
os.environ["GLOG_v"] = "3"  # 0-DEBUG, 1-INFO, 2-WARNING, 3-ERROR
logging.getLogger("mindspore").setLevel(logging.ERROR)
logging.getLogger("absl").disabled = True

import numpy as np
import mindspore as ms
import mindspore.context as context
from multipledispatch import dispatch
import random
ms.set_context(enable_graph_kernel=True)
def test():
    shape1 = [17,18,1,1,18]
    shape2 = [17,18,2,1,18]
    input1 = ms.Tensor(np.random.normal(size=shape1), dtype=ms.float32)
    input2 = ms.Tensor(np.random.normal(size=shape2), dtype=ms.float32)
    print(f"input1: {input1.shape}")
    print(f"input2: {input2.shape}")
    out = ms.ops.concat([input1, input2], 2)
    print(f"out: {out.shape}")


from nnsmith.abstract.op import AbsOpBase, AbsTensor, Reshape
from nnsmith.gir import GraphIR
from nnsmith.materialize import Model, Oracle
from nnsmith.materialize.mindspore.forward import ALL_MS_OPS
from nnsmith.materialize.mindspore.msnet import MSNet, Instr
from nnsmith.util import register_seed_setter

MSNetCallable = Callable[..., Dict[str, ms.Tensor]]

#astype与cast的效果一致 TensorFlow的cast和MindSpore的astype在核心功能上是等价的
@dispatch(dict)
def randn_from_specs(specs: Dict[str, ms.Tensor]) -> Dict[str, ms.Tensor]:
    return {
        name: ms.ops.normal(shape=spec.shape, mean=0.0, stddev=1.0).astype(spec.dtype)
        for name, spec in specs.items()
    }

def np_dict_from_ms(x: Dict[str, ms.Tensor]) -> Dict[str, np.ndarray]:
    """将MindSpore张量字典转换为NumPy数组字典"""
    return {key: value.asnumpy() for key, value in x.items()}

def ms_dict_from_np(x: Dict[str, np.ndarray]) -> Dict[str, ms.Tensor]:
    """将NumPy数组字典转换为MindSpore张量字典"""
    return {key: ms.Tensor(value) for key, value in x.items()}

class PynativeModeCtx:
    """动态图模式上下文管理器"""
    def __init__(self, pynative: bool) -> None:
        assert isinstance(pynative, bool), f"参数必须是布尔值，而不是 {pynative.__class__}."
        self.pynative = pynative

    def __enter__(self) -> None:
        self.old_mode = context.get_context("mode")
        if self.pynative:
            context.set_context(mode=context.PYNATIVE_MODE)
        else:
            context.set_context(mode=context.GRAPH_MODE)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        context.set_context(mode=self.old_mode)


class MSModel(Model, ABC):
    """MindSpore模型的包装类
    仅存储网络。其他信息如I/O信息暂时生成。
    其他值如I/O值应由用户管理。
    """

    def __init__(self, ir: GraphIR) -> None:
        super().__init__()
        self.ir = ir
        self.net = MSNet(ir=ir)

    @property
    def gir(self) -> GraphIR:
        return self.ir

    @classmethod
    def from_gir(cls: Type["MSModel"], ir: GraphIR, **kwargs) -> "MSModel":
        return cls(ir)

    @property
    def version(self) -> str:
        return ms.__version__

    @property
    def native_model(self) -> MSNet:
        return self.net

    @property
    def input_like(self) -> Dict[str, AbsTensor]:
        return {ik: self.ir.vars[ik] for ik in self.ir.input_var()}

    @property
    def output_like(self) -> Dict[str, AbsTensor]:
        return {ok: self.ir.vars[ok] for ok in self.ir.leaf_var()}

    @property
    def input_specs(self) -> Dict[str, ms.Tensor]:
        ret: Dict[str, ms.Tensor] = {}
        for k, aten in self.input_like.items():
            ret[k] = ms.Tensor(np.random.normal(size=aten.shape), dtype=aten.dtype.mindspore())
        return ret

    @staticmethod
    def name_suffix() -> str:
        return ""

    @staticmethod
    def dot_name() -> str:
        """返回DOT文件的名称"""
        return "graph.dot"

    def make_oracle(
            self, inputs: Dict[str, ms.Tensor] = None
    ) -> Oracle:
        assert not self.needs_grad_check(), "grad_check is not supported in MindSpore"
        
        # test()
        # exit()

        if inputs is None or (inputs and isinstance(list(inputs.values())[0], ms.Tensor) and list(inputs.values())[0].shape == ()):
            # 如果输入为空或者输入是Tensor类型的规格描述(类似TF中的TensorSpec)
            input_dict = self.random_inputs()
        else:
            input_dict = inputs
        # print(f"input_dict: {[(key, value.shape) for key, value in input_dict.items()]}")
        # print(f"spec: {self.input_specs}")
        output_dict = self.run_pynative(input_dict)

        if all(isinstance(value, ms.Tensor) for _, value in input_dict.items()):
            input_dict = np_dict_from_ms(input_dict)
        if all(isinstance(value, ms.Tensor) for _, value in output_dict.items()):
            output_dict = np_dict_from_ms(output_dict)

        return Oracle(input_dict, output_dict, provider="ms[cpu] pynative")

    def dump(self, path: PathLike = "saved_msmodel") -> None:
        os.makedirs(path, exist_ok=True)
        # 保存gir.pkl
        with open(os.path.join(path, MSModel.gir_name()), "wb") as f:
            pickle.dump(self.ir, f)
            
        # 保存计算图的DOT表示
        dot_str = self.ir.to_dot()
        with open(os.path.join(path, MSModel.dot_name()), "w") as f:
            f.write(dot_str)
            
        # 保存为.mindir文件（易因大张量导致内存问题，做保护）
        with self.device_context():
            model_path = os.path.join(path, MSModel.mindir_name())
            if os.getenv("NNSMITH_MS_SKIP_EXPORT", "0") == "1":
                print("[MSModel] Skip exporting mindir because NNSMITH_MS_SKIP_EXPORT=1")
                return
            if self._has_invalid_reshape():
                print("[MSModel] Skip exporting mindir due to invalid reshape target")
                return
            try:
                # 不需要添加.mindir扩展名，因为name_suffix()已经提供了它
                # 这样使用时路径将是: path/model.mindir
                ms.export(
                    self.net,
                    inputs=self.input_specs,
                    file_name=model_path,
                    file_format="MINDIR",
                )
            except MemoryError:
                print("[MSModel] Skip exporting mindir due to MemoryError")
            except Exception as exc:
                # 其他异常也不阻塞整体流程
                print(f"[MSModel] Skip exporting mindir due to error: {exc}")

    def _has_invalid_reshape(self) -> bool:
        """Pre-check reshape product before invoking MindSpore export."""
        for inst in self.ir.insts:
            op = inst.iexpr.op
            if not isinstance(op, Reshape):
                continue

            in_key = inst.iexpr.args[0]
            in_shape = tuple(self.ir.vars[in_key].shape)
            in_prod = int(np.prod(in_shape)) if in_shape else 1

            tgt = list(op.target_shape)
            if tgt.count(-1) > 1:
                return True

            if -1 in tgt:
                neg_idx = tgt.index(-1)
                known_prod = int(np.prod([dim for i, dim in enumerate(tgt) if i != neg_idx]))
                if known_prod == 0 or in_prod % known_prod != 0:
                    return True
                tgt[neg_idx] = in_prod // known_prod

            tgt_prod = int(np.prod(tgt)) if tgt else 1
            if tgt_prod != in_prod:
                return True

        return False

    def dump_with_oracle(
            self,
            path: PathLike,
            inputs: Dict[str, ms.Tensor] = None,
    ) -> None:
        self.dump(path)
        oracle = self.make_oracle(inputs)
        oracle.dump(os.path.join(path, Oracle.name()))

    @classmethod
    def load(cls, path: PathLike) -> "MSModel":
        with open(os.path.join(path, cls.gir_name()), "rb") as f:
            gir: GraphIR = pickle.load(f)
        model = cls(gir)
        # 加载.mindir模型
        # 构造完整路径：基本路径 + 模型名 + 扩展名
        model_file = os.path.join(path, MSModel.mindir_name() + cls.name_suffix())
        graph = ms.load_mindir(model_file)
        model.net = graph
        return model

    @staticmethod
    def gir_name() -> str:
        return "gir.pkl"

    @staticmethod
    def in_out_pkl_name():
        return "in_out.pkl"

    @staticmethod
    def mindir_name():
        return "ms"  # 将从"mindir"改为"model"作为基本文件名

    def random_inputs(self) -> Dict[str, ms.Tensor]:
        """生成随机输入，并确保所有输入形状兼容"""
        specs = self.input_specs
        
        result = {}
        for name, spec in specs.items():
            # 生成随机张量，使用通用形状
            result[name] = ms.Tensor(
                np.random.uniform(
                    low=-100.0, 
                    high=100.0,
                    # size=common_shape
                    size=spec.shape
                ),
                dtype=spec.dtype
            )
        
        return result

    def concrete_net(
            self, inputs: Dict[str, ms.Tensor | ms.Tensor] | None = None
        ) -> MSNetCallable:
        if inputs is None:
            inputs = self.input_specs
        return self.net.construct

    def refine_weights(self) -> None:
        pass

    def run_pynative(self, inputs: Dict[str, ms.Tensor]) -> Dict[str, ms.Tensor]:
        with PynativeModeCtx(True), self.device_context():  # 启用动态图执行
            results = self.net(**inputs)
        return results

    @staticmethod
    def operators() -> List[Type[AbsOpBase]]:
        return list(ALL_MS_OPS)

    @staticmethod
    def import_libs() -> List[str]:
        return ["import mindspore as ms"]

    @staticmethod
    def add_seed_setter() -> None:
        register_seed_setter("mindspore", ms.set_seed, overwrite=True)

    @staticmethod
    def const(data):
        return lambda: ms.Tensor(data)

    def make_weights_consist_with_other(self, other_model: Model):
        assert isinstance(other_model, MSModel)
        assert set(self.net.special_op.keys()) == set(other_model.net.special_op.keys())
        for op_index in self.net.special_op.keys():
            self_op = self.net.instructions[self.net.special_op[op_index]].fwd_fn
            other_op = other_model.net.instructions[other_model.net.special_op[op_index]].fwd_fn
            assert self_op.__class__ == other_op.__class__
            if isinstance(self_op, ms.nn.Cell):
                print(f"ms.nn.Cell index: {op_index}")
                # 复制参数
                for self_param, other_param in zip(self_op.get_parameters(), other_op.get_parameters()):
                    self_param.set_data(other_param.data)
            elif op_index in self.net.constant_record:
                # 处理常量
                other_constant = other_op()
                instructions_index = self.net.special_op[op_index]
                instruction = self.net.instructions[instructions_index]
                self.net.instructions[instructions_index] = Instr(self.const(other_constant), instruction.inp_keys,
                                                                  instruction.out_keys)

    def corresponding_input_map(self, other_model: Model) -> Dict[str, str]:
        assert isinstance(other_model, MSModel)
        name_map = {}
        for op_index in self.net.input_name_map.keys():
            if op_index in other_model.net.input_name_map:
                self_input_name = self.net.input_name_map[op_index]
                other_input_name = other_model.net.input_name_map[op_index]
                name_map[self_input_name] = other_input_name
        return name_map

    def device_context(self):
        """设备上下文，由子类实现"""
        raise NotImplementedError


class MSModelCPU(MSModel):
    def device_context(self):
        """返回CPU设备上下文"""
        class DeviceContext:
            def __enter__(self):
                ms.set_device("CPU")
                return self
            
            def __exit__(self, *args):
                pass
        
        return DeviceContext()


class MSModelGPU(MSModel):
    def device_context(self):
        """返回GPU设备上下文"""
        class DeviceContext:
            def __enter__(self):
                ms.set_device("GPU")
                return self
            
            def __exit__(self, *args):
                pass
        
        return DeviceContext()


class MSModelAscend(MSModel):
    def device_context(self):
        """返回Ascend设备上下文"""
        class DeviceContext:
            def __enter__(self):
                ms.set_device("Ascend")
                return self
            
            def __exit__(self, *args):
                pass
        
        return DeviceContext()
