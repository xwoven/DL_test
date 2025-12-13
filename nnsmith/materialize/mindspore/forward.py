from functools import partial
from typing import List, Type

import mindspore as ms
import numpy as np
import mindspore.ops as ops

from nnsmith.abstract.op import *
from nnsmith.materialize import framework_operator_impl
from nnsmith.materialize.mindspore.dialect import *

# core dialect + MindSpore特有的操作符
MS_REALIZABLE_OPS = FULL_OPERATOR_SETS["core"] + FULL_OPERATOR_SETS["mindspore"]
ALL_MS_OPS: List[Type[AbsOpBase]] = []

operator_impl = partial(framework_operator_impl, MS_REALIZABLE_OPS, ALL_MS_OPS)


@operator_impl(Constant)
def forward_fn(op: Constant):
    dtype = op.abs_tensor.dtype.mindspore()
    data = ms.Tensor(np.random.normal(size=op.abs_tensor.shape), dtype)
    return lambda: ms.Tensor(data, dtype=dtype)


@operator_impl(MatMul)
def forward_fn(op: MatMul):
    def _matmul(x, y):
        return ops.matmul(x, y)

    return _matmul


# 一元/激活算子
@operator_impl(Abs)
def forward_fn(op: Abs):
    return ops.abs


@operator_impl(ReLU)
def forward_fn(op: ReLU):
    return ops.relu


@operator_impl(Sigmoid)
def forward_fn(op: Sigmoid):
    return ops.sigmoid


@operator_impl(GELU)
def forward_fn(op: GELU):
    return ops.gelu


@operator_impl(LeakyReLU)
def forward_fn(op: LeakyReLU):
    return ops.leaky_relu


@operator_impl(PReLU)
def forward_fn(op: PReLU):
    # 部分图生成阶段可能未填充 weight，这里兜底按通道数或 1 初始化
    if "weight" not in op.extra_attrs or op.extra_attrs["weight"] is None:
        if op.input_like and op.input_like[0].ndims >= 2:
            ch = op.input_like[0].shape[1] if isinstance(op.input_like[0].shape[1], int) else 1
        else:
            ch = 1
        op.extra_attrs["weight"] = ch
    channels = op.extra_attrs["weight"]
    weight = ms.Tensor(np.random.uniform(0, 1, size=channels).astype(np.float32))

    def _prelu(x):
        return ops.prelu(x, weight)

    return _prelu


@operator_impl(Ceil)
def forward_fn(op: Ceil):
    return ops.ceil


@operator_impl(Floor)
def forward_fn(op: Floor):
    return ops.floor


@operator_impl(Round)
def forward_fn(op: Round):
    return ops.round


@operator_impl(Clip)
def forward_fn(op: Clip):
    if op.input_like[0].dtype in DTYPE_GEN_FLOATS:
        return lambda x: ops.clip_by_value(x, -1.5, 1.5)
    return lambda x: ops.clip_by_value(x, -1, 1)


@operator_impl(Neg)
def forward_fn(op: Neg):
    return ops.neg


@operator_impl(Sqrt)
def forward_fn(op: Sqrt):
    return ops.sqrt


@operator_impl(Log2)
def forward_fn(op: Log2):
    return ops.log2


@operator_impl(Softmax)
def forward_fn(op: Softmax):
    return ops.softmax


@operator_impl(Sin)
def forward_fn(op: Sin):
    return ops.sin


@operator_impl(Cos)
def forward_fn(op: Cos):
    return ops.cos


@operator_impl(Tan)
def forward_fn(op: Tan):
    return ops.tan


@operator_impl(Asin)
def forward_fn(op: Asin):
    return ops.asin


@operator_impl(Acos)
def forward_fn(op: Acos):
    return ops.acos


# 广播二元算子
@operator_impl(Add)
def forward_fn(op: Add):
    return ops.add


@operator_impl(Sub)
def forward_fn(op: Sub):
    return ops.sub


@operator_impl(Mul)
def forward_fn(op: Mul):
    return ops.mul


@operator_impl(Div)
def forward_fn(op: Div):
    return ops.div


@operator_impl(Pow)
def forward_fn(op: Pow):
    return ops.pow


@operator_impl(Min)
def forward_fn(op: Min):
    return ops.minimum


@operator_impl(Max)
def forward_fn(op: Max):
    return ops.maximum


# 比较和逻辑算子
@operator_impl(Equal)
def forward_fn(op: Equal):
    return ops.equal


@operator_impl(Greater)
def forward_fn(op: Greater):
    return ops.greater


@operator_impl(Less)
def forward_fn(op: Less):
    return ops.less


@operator_impl(And)
def forward_fn(op: And):
    return ops.logical_and


@operator_impl(Or)
def forward_fn(op: Or):
    return ops.logical_or


@operator_impl(Xor)
def forward_fn(op: Xor):
    return ops.logical_xor


@operator_impl(Where)
def forward_fn(op: Where):
    return ops.where


# 形状变换
@operator_impl(Reshape)
def forward_fn(op: Reshape):
    target_shape = tuple(op.target_shape)

    def _reshape(x):
        x_shape = tuple(x.shape)
        x_prod = int(np.prod(x_shape)) if x_shape else 1

        tgt = list(target_shape)

        if tgt.count(-1) > 1:
            raise ValueError(f"Invalid Reshape target with multiple -1: {tgt}")

        if -1 in tgt:
            neg_idx = tgt.index(-1)
            known_prod = int(np.prod([dim for i, dim in enumerate(tgt) if i != neg_idx]))
            if known_prod == 0 or x_prod % known_prod != 0:
                raise ValueError(
                    f"Invalid Reshape: input prod {x_prod}, target prod {known_prod} (with -1)"
                )
            tgt[neg_idx] = x_prod // known_prod

        tgt_prod = int(np.prod(tgt)) if tgt else 1
        if tgt_prod != x_prod:
            raise ValueError(
                f"Invalid Reshape: input prod {x_prod}, target prod {tgt_prod}, target {tgt}"
            )

        return ops.reshape(x, tuple(tgt))

    return _reshape


@operator_impl(Transpose)
def forward_fn(op: Transpose):
    def _transpose(x):
        aten = op.input_like[0]
        dim0, dim1 = op._init_swap_dims(aten.shape)
        perm = list(range(aten.ndims))
        perm[dim0], perm[dim1] = perm[dim1], perm[dim0]
        return ops.transpose(x, tuple(perm))

    return _transpose


@operator_impl(Squeeze)
def forward_fn(op: Squeeze):
    if op.extra_attrs["reduce_dim"] is not None:
        return lambda x: ops.squeeze(x, axis=op.extra_attrs["reduce_dim"])
    return lambda x: ops.squeeze(x)


@operator_impl(Unsqueeze)
def forward_fn(op: Unsqueeze):
    return lambda x: ops.expand_dims(x, axis=op.extra_attrs["expand_dim"])


@operator_impl(Concat)
def forward_fn(op: Concat):
    axis = op.extra_attrs["axis"]

    def _concat(*args):
        return ops.concat(args, axis=axis)

    return _concat


@operator_impl(Split)
def forward_fn(op: Split):
    axis = op.extra_attrs["axis"]
    num_splits = op.arity

    def _split(x):
        return ops.Split(axis, num_splits)(x)

    return _split


@operator_impl(Slice)
def forward_fn(op: Slice):
    reg = op.extra_attrs["region"]
    shape = op.input_like[0].shape
    dim_s = shape[op.extra_attrs["axis"]]
    start, end = op.start, op.end
    if reg in ["left", "mid"]:
        start -= dim_s
    if reg == "left" and end < dim_s and end != Slice.INT_MAX:
        end -= dim_s
    idx = tuple(
        slice(None, None) if i != op.extra_attrs["axis"] else slice(start, end, op.step)
        for i in range(op.extra_attrs["ndims"])
    )

    return lambda x: x[idx]


# 归约与索引
@operator_impl(ReduceSum)
def forward_fn(op: ReduceSum):
    axis = op.extra_attrs.get("reduce_dim")
    return lambda x: ops.reduce_sum(x, axis=axis)

@operator_impl(ReduceMean)
def forward_fn(op: ReduceMean):
    axis = op.extra_attrs.get("reduce_dim")
    return lambda x: ops.reduce_mean(x, axis=axis)


@operator_impl(ReduceMax)
def forward_fn(op: ReduceMax):
    axis = op.extra_attrs.get("reduce_dim")
    return lambda x: ops.reduce_max(x, axis=axis)


@operator_impl(ReduceMin)
def forward_fn(op: ReduceMin):
    axis = op.extra_attrs.get("reduce_dim")
    return lambda x: ops.reduce_min(x, axis=axis)


@operator_impl(ReduceProd)
def forward_fn(op: ReduceProd):
    axis = op.extra_attrs.get("reduce_dim")
    def _reduce_prod(x):
        if hasattr(ops, "reduce_prod"):
            return ops.reduce_prod(x, axis=axis)
        # 兼容旧版 MindSpore 使用 prod
        return ops.prod(x, axis=axis)

    return _reduce_prod


@operator_impl(ArgMax)
def forward_fn(op: ArgMax):
    axis = op.extra_attrs.get("reduce_dim")
    return lambda x: ops.argmax(x, axis=axis).astype(ms.int64)


@operator_impl(ArgMin)
def forward_fn(op: ArgMin):
    axis = op.extra_attrs.get("reduce_dim")
    return lambda x: ops.argmin(x, axis=axis).astype(ms.int64)


@operator_impl(Tril)
def forward_fn(op: Tril):
    return lambda x: ops.tril(x, diagonal=op.diagonal)


@operator_impl(Triu)
def forward_fn(op: Triu):
    return lambda x: ops.triu(x, diagonal=op.diagonal)
