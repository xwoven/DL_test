import random
from typing import List, Tuple, Type, Union

from nnsmith.abstract.arith import *
from nnsmith.abstract.dtype import (
    DTYPE_GEN_ALL, 
    DTYPE_GEN_COMPLEX, 
    DTYPE_GEN_FLOATS, 
    DTYPE_GEN_FLOATS_INTS,
    DTYPE_GEN_INTS, 
    DTYPE_GEN_NON_BOOL,
    DType
)
from nnsmith.abstract.op import (
    AbsOpBase,
    BcastBinaryOp,
    BinaryOpBase,
    Clip,
    ElementWiseUnaryOp,
    Greater,
    Less,
    MatMul,
    Max,
    Min,
    PReLU,
    Concat,
    UnaryOpBase,
    mark_materialize,
    rank_all,
    rank_from,
)
from nnsmith.abstract.tensor import AbsTensor
from nnsmith.error import ConstraintCheck



@mark_materialize("mindspore")
class MSClip(Clip):
    # 只支持浮点和整型，不支持复数类型
    in_dtypes = [(i,) for i in DTYPE_GEN_FLOATS_INTS]
    out_dtypes = [(i,) for i in DTYPE_GEN_FLOATS_INTS]


@mark_materialize("mindspore")
class MSMin(Min):
    # 只支持浮点和整型，不支持复数类型
    in_dtypes = [(i, i) for i in DTYPE_GEN_FLOATS_INTS]
    out_dtypes = [(i,) for i in DTYPE_GEN_FLOATS_INTS]

@mark_materialize("mindspore")
class MSMax(Max):
    # 只支持浮点和整型，不支持复数类型
    in_dtypes = [(i, i) for i in DTYPE_GEN_FLOATS_INTS]
    out_dtypes = [(i,) for i in DTYPE_GEN_FLOATS_INTS]


@mark_materialize("mindspore")
class MSGreater(Greater):
    # 排除复数类型
    in_dtypes = [(i, i) for i in DTYPE_GEN_FLOATS_INTS]
    out_dtypes = [(DType.bool,)]


@mark_materialize("mindspore")
class MSLess(Less):
    # 排除复数类型
    in_dtypes = [(i, i) for i in DTYPE_GEN_FLOATS_INTS]
    out_dtypes = [(DType.bool,)]

# 
@mark_materialize("mindspore")
class MSPReLU(PReLU):
    # 只支持浮点类型
    in_dtypes = [(i,) for i in DTYPE_GEN_FLOATS]
    out_dtypes = [(i,) for i in DTYPE_GEN_FLOATS]

    def __init__(self):
        super().__init__()
        self.inp_ranks = [rank_all()]
        self.out_ranks = [rank_all()]
        # 默认按通道初始化权重
        if "weight" not in self.extra_attrs:
            self.extra_attrs["weight"] = 1

    def requires(self, input_shapes: List[AbsTensor]) -> List[z3.ExprRef]:
        if input_shapes[0].ndims >= 2:
            channels = (
                input_shapes[0].shape[1]
                if isinstance(input_shapes[0].shape[1], int)
                else 1
            )
            self.extra_attrs["weight"] = channels
        else:
            self.extra_attrs["weight"] = 1
        return []

    def deduct_inp_ranks_and_dtype(
        self, out_abs_tensor: List[AbsTensor]
    ) -> List[Tuple[int, DType]]:
        return [(out_abs_tensor[0].ndims, out_abs_tensor[0].dtype)]


@mark_materialize("mindspore")
class MSMatMul(MatMul):
    in_dtypes = [(i, i) for i in DTYPE_GEN_FLOATS_INTS]
    out_dtypes = [(i,) for i in DTYPE_GEN_FLOATS_INTS]

    def __init__(self):
        super().__init__()
        # 支持2D和3D输入，与TensorFlow一致
        self.inp_ranks = [(2, 3), (2, 3)]
        self.out_ranks = [(2, 3)]

    def deduct_inp_ranks_and_dtype(
        self, out_abs_tensor: List[AbsTensor]
    ) -> List[Tuple[int, DType]]:
        if out_abs_tensor[0].ndims == 2:
            # 如果输出是2D，则两个输入都是2D矩阵
            return [
                (2, out_abs_tensor[0].dtype),
                (2, out_abs_tensor[0].dtype),
            ]
        # 如果输出是3D，则至少有一个输入是3D
        # 随机选择一个输入是2D还是3D
        ranks = [3, random.choice([2, 3])]
        random.shuffle(ranks)  # 随机决定哪个输入是较高维度
        return [
            (ranks[0], out_abs_tensor[0].dtype),
            (ranks[1], out_abs_tensor[0].dtype),
        ]

@mark_materialize("mindspore")
class Dense(UnaryOpBase):
    in_dtypes = [(DType.float32,), (DType.float64,)]
    out_dtypes = [(DType.float32,), (DType.float64,)]

    def __init__(self, ifeat: Union[int, z3.ExprRef], ofeat: Union[int, z3.ExprRef]):
        super().__init__()
        self.ifeat = ifeat  # 输入特征数（对应MindSpore的in_channels）
        self.ofeat = ofeat  # 输出特征数（对应MindSpore的out_channels）
        self.inp_ranks = [
            rank_from(2)
        ]  # MindSpore Dense层要求输入至少是2D的，最后一维作为特征维度
        self.out_ranks = [rank_from(2)]

    def type_transfer(self, input_shapes: List[AbsTensor]) -> List[AbsTensor]:
        assert len(input_shapes) == 1, "Dense只接受一个输入，但得到了{}个".format(
            len(input_shapes)
        )
        return [
            AbsTensor(
                shape=[*input_shapes[0].shape[:-1], self.ofeat],
                dtype=input_shapes[0].dtype,
            )
        ]

    def requires(self, input_shapes: List[AbsTensor]) -> List[z3.ExprRef]:
        ConstraintCheck.true(input_shapes[0].ndims >= 2)
        return [
            nnsmith_ge(self.ifeat, 1),
            nnsmith_ge(self.ofeat, 1),
            nnsmith_eq(input_shapes[0].shape[-1], self.ifeat),
        ]

    def deduct_inp_ranks_and_dtype(
        self, out_abs_tensor: List[AbsTensor]
    ) -> List[Tuple[int, DType]]:
        return [(out_abs_tensor[0].ndims, out_abs_tensor[0].dtype)]



@mark_materialize("mindspore")
class SquaredDifference(BcastBinaryOp):
    pass


@mark_materialize("mindspore")
class Reverse(UnaryOpBase):
    in_dtypes = [(i,) for i in DTYPE_GEN_ALL]
    out_dtypes = [(i,) for i in DTYPE_GEN_ALL]

    def __init__(self):
        super().__init__()
        self.inp_ranks = [rank_from(1)]
        self.out_ranks = [rank_from(1)]

    def _init_axis(self, input_shape: List[Union[int, z3.ExprRef]]):
        if "axis" not in self.extra_attrs:
            axis = []
            for i in range(len(input_shape)):
                if random.random() < 0.5:
                    axis.append(i)
            self.extra_attrs["axis"] = axis
        ConstraintCheck.le(len(self.extra_attrs["axis"]), len(input_shape))
        if self.extra_attrs["axis"]:
            ConstraintCheck.lt(max(self.extra_attrs["axis"]), len(input_shape))
        return self.extra_attrs["axis"]

    def type_transfer(self, input_shapes: List[AbsTensor]) -> List[AbsTensor]:
        _ = self._init_axis(input_shapes[0].shape)
        return input_shapes

    def requires(self, input_shapes):
        _ = self._init_axis(input_shapes[0].shape)
        return super().requires(input_shapes)

    def deduct_inp_ranks_and_dtype(
        self, out_abs_tensor: List[AbsTensor]
    ) -> List[Tuple[int, DType]]:
        return [
            (out_abs_tensor[0].ndims, out_abs_tensor[0].dtype),
        ]








