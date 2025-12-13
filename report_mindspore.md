# [GPU]float16精度下where算子与内存布局交互导致数值计算不一致

#### 1.Describe the current behavior / 问题描述 (Mandatory / 必填)

在MindSpore GPU模式下使用float16数据类型时，两个数学上等价的模型仅因where算子操作顺序和内存布局差异而产生完全不同的结果。
具体来说，当where算子与标量广播结合使用，且涉及不同的内存布局（如通过concat+split操作改变）时，会产生高达56.7%的元素不匹配，有些区域计算结果完全不同（如全变为0）。

#### 2.Environment / 环境信息 (Mandatory / 必填)

- **Hardware Environment / 硬件环境(Mandatory / 必填)**:

| 后端类型 | 硬件具体类别            |
| -------- | ----------------------- |
| GPU      | NVIDIA GeForce GTX 1630 |

- **Software Environment / 软件环境 (Mandatory / 必填)**:

| Software             | Version                         |
| -------------------- | ------------------------------- |
| MindSpore            | mindspore-dev 2.6.0.dev20250316 |
| CUDA                 | 11.6                            |
| Python               | Python 3.10.16                  |
| OS platform          | Ubuntu 18.04                    |
| GCC/Compiler version | GCC 9.4.0                       |

#### 3.Related testcase / 关联用例 (Mandatory / 必填)

- **Excute Mode / 执行模式**:
  - PyNative Mode
  - O0

#### 4.Steps to reproduce the issue / 重现步骤 (Mandatory / 必填)

1. 创建了两个模型T1Model和T2Model，它们在数学上应该产生完全相同的结果：


```python
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
import numpy as np

class T1Model(nn.Cell):
    def __init__(self):
        super(T1Model, self).__init__()
        self.v2_0 = ms.Tensor(np.array([1.0], dtype=np.float16))
        
    def construct(self, v3_0, v1_0):
        v7_0 = ops.squeeze(self.v2_0)             # core.Squeeze(dim=0)
        v8_0 = ops.relu(v3_0)                     # core.ReLU
        v0_0 = ops.tan(v7_0)                      # core.Tan
        v6_0 = ops.transpose(v8_0, (0, 2, 1))     # core.Transpose
        v4_0 = ops.where(v1_0, v6_0, v7_0)        # core.Where
        v5_0 = ops.reshape(v4_0, v4_0.shape)      # core.Reshape
        
        return v5_0  # 返回v5_0作为最终输出

class T2Model(nn.Cell):
    def __init__(self):
        super(T2Model, self).__init__()
        self.v5_0 = ms.Tensor(np.array([1.0], dtype=np.float16))
        
    def construct(self, v0_0, v10_0):
        v1_0 = ops.relu(v0_0)                      # core.ReLU
        v2_0 = ops.transpose(v1_0, (0, 2, 1))      # core.Transpose
        v3_0 = ops.concat((v2_0, v2_0), axis=1)    # Concat {'axis'= 1}
        v4_0 = ops.concat((v3_0, v3_0), axis=1)    # Concat {'axis'= 1}
        v6_0 = ops.squeeze(self.v5_0)              # core.Squeeze(dim=0)
        v7_0 = ops.tan(v6_0)                       # core.Tan
        v9_0, _ = ops.split(v3_0, v3_0.shape[1] // 2, axis=1)  
        v11_0 = ops.where(v10_0, v9_0, v6_0)       # core.Where
        v12_0 = ops.reshape(v11_0, v11_0.shape)    # core.Reshape
        
        return v12_0  # 返回v12_0作为最终输出

def reproduce_bug():
    
    t1_model = T1Model()
    t2_model = T2Model()

    np.random.seed(42)
    
    small_shape = (1, 5, 6)
    v3_0_t1 = ms.Tensor(np.random.uniform(-100, 100, small_shape).astype(np.float16))
    v1_0_t1 = ms.Tensor(np.random.choice([True, False], size=(1, 1, 5)))
    
    v0_0_t2 = v3_0_t1
    v10_0_t2 = v1_0_t1
    
    max_diff_overall = 0
    max_run = 5  
    
    for run in range(max_run):
        if run > 0:
            v3_0_t1 = ms.Tensor(np.random.uniform(-100, 100, small_shape).astype(np.float16))
            v1_0_t1 = ms.Tensor(np.random.choice([True, False], size=(1, 1, 5)))
            v0_0_t2 = v3_0_t1
            v10_0_t2 = v1_0_t1
        
        t1_output = t1_model(v3_0_t1, v1_0_t1)
        t2_output = t2_model(v0_0_t2, v10_0_t2)
        
        abs_diff = np.abs(t1_output.asnumpy() - t2_output.asnumpy())
        current_max_diff = np.max(abs_diff)
        
        if current_max_diff > max_diff_overall:
            max_diff_overall = current_max_diff
            best_t1_output = t1_output
            best_t2_output = t2_output
            best_input = v3_0_t1
            best_mask = v1_0_t1
    
    t1_output = best_t1_output
    t2_output = best_t2_output
    
    print("\n输出形状:")
    print("T1 v5_0:", t1_output.shape)
    print("T2 v12_0:", t2_output.shape)
    
    # 打印完整输出值
    print("\nT1模型输出:")
    print(t1_output.asnumpy()[0])
    print("\nT2模型输出:")
    print(t2_output.asnumpy()[0])
    
    if np.allclose(t1_output.asnumpy(), t2_output.asnumpy(), rtol=0.01, atol=0):
        print("\n输出一致")
    else:
        mismatched = ~np.isclose(t1_output.asnumpy(), t2_output.asnumpy(), rtol=0.01, atol=0)
        mismatched_count = np.sum(mismatched)
        total_elements = t1_output.size
        mismatch_percentage = 100.0 * mismatched_count / total_elements
        
        print("\n不匹配元素数量: {} / {} ({:.1f}%)".format(
            mismatched_count, total_elements, mismatch_percentage))
        

if __name__ == "__main__":
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("GPU")  # 使用GPU设备以便复现
    reproduce_bug()


```

#### 5.Describe the expected behavior / 预期结果 (Mandatory / 必填)

**【预期结果】**: T1和T2模型推理的结果应该一致

#### 6.Related log / screenshot / 日志 / 截图 (Mandatory / 必填)

报错关键日志截图:

![alt text](image.png)