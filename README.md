# Rosetta-Fuzzer 🗿

**Bridging the Gap for Deep Learning Compiler Fuzzing via LLM-Driven Adaptation**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-green)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-MindSpore%20|%20OpenVINO%20|%20MNN-orange)]()

## 📖 Introduction

**Rosetta-Fuzzer** is an automated fuzzing framework designed to rapidly adapt deep learning compiler fuzzers to new backends (e.g., **MindSpore**, **OpenVINO**, **MNN**) using Large Language Models (LLMs).

Just as the **Rosetta Stone** unlocked the secrets of ancient hieroglyphs, **Rosetta-Fuzzer** translates abstract graph intermediate representations (IR) into framework-specific operator implementations automatically. This significantly reduces the manual effort required to support new DL frameworks in fuzzing campaigns.

## ✨ Key Features

- **🤖 LLM-Driven Auto-Adaptation**: Automatically generates operator lowering code (e.g., `forward` functions) for new frameworks using LLMs (e.g., GPT-4, DeepSeek).
- **🔄 Self-Correcting Loop**: Implements a "Generation-Verification-Refinement" loop where execution errors are fed back to the LLM to fix generated code iteratively.
- **🚀 Multi-Backend Support**: Successfully adapted for **MindSpore**, **OpenVINO**, and **MNN**, enabling immediate fuzzing capabilities on these platforms.
- **🐛 Effective Bug Finding**: Inherits the powerful graph generation and equality saturation capabilities of [NNSmith](https://github.com/seclab-ucr/nnsmith) / PolyJuice to detect crash and inconsistency bugs.

## 🛠️ Architecture

Rosetta-Fuzzer extends the existing fuzzing infrastructure with an **Auto-Adapter** module:

1.  **Spec Extraction**: Extracts operator specifications (inputs, attributes) from the fuzzer's abstract IR.
2.  **Prompt Engineering**: Constructs context-aware prompts with RAG (Retrieval-Augmented Generation) from framework documentation.
3.  **Code Generation**: LLM generates the backend-specific implementation (e.g., mapping `nnsmith.op.Conv2d` to `mindspore.nn.Conv2d`).
4.  **Verification**: The generated code is tested against reference implementations.
5.  **Fuzzing**: Once adapted, the backend is plugged into the standard fuzzing loop.

## ⚡ Getting Started

### Prerequisites

- Python 3.8+
- [MindSpore](https://www.mindspore.cn/) (for MindSpore backend)
- [OpenVINO](https://docs.openvino.ai/) (for OpenVINO backend)
- [MNN](https://github.com/alibaba/MNN) (for MNN backend)
- Rust (for the equality saturation engine)

### Installation

```bash
# Clone the repository
git clone https://github.com/xwoven/Rosetta-Fuzzer.git
cd Rosetta-Fuzzer

# Create and activate conda environment (Recommended)
conda env create -f environment.yml
conda activate Rosetta

# Setup environment variables
export PYTHONPATH="$PWD"
# If using the equality saturation helper
export EQ_HELPER_PATH="$PWD/libdl_compiler_fuzzer_helper.so"
```

### Usage

#### 1. Run Fuzzing

To fuzz MindSpore using the adapted backend:

```bash
python3 nnsmith/cli/equivalent_fuzz.py \
  fuzz.time=10min \
  model.type=mindspore \
  backend.type=mindspore \
  backend.target=cpu \
  fuzz.root=/home/nanchang/xw/ms_test/report_mindspore \
  debug.viz=true \
  mgen.max_nodes=5
```

To fuzz OpenVINO:

```bash
python3 nnsmith/cli/equivalent_fuzz.py \
  fuzz.time=10min \
  model.type=onnx \
  backend.type=openvino \
  backend.target=cpu \
  fuzz.root=/home/nanchang/xw/ms_test/report_open \
  debug.viz=true \
  mgen.max_nodes=5
```

To fuzz MNN:

```bash
python3 nnsmith/cli/equivalent_fuzz.py \
  fuzz.time=10min \
  model.type=onnx \
  backend.type=mnn \
  backend.target=cpu \
  fuzz.root=./report_mnn \
  debug.viz=true \
  mgen.max_nodes=5
```

## 🏆 Trophies

Rosetta-Fuzzer has found multiple bugs in widely used DL compilers. Here are some examples:

| ID | Backend | Type | Status | Description |
|----|---------|------|--------|-------------|
| #1 | MindSpore | Inconsistency | Reported | `Where` operator with `float16` and specific memory layout causes numerical mismatch |
| #2 | OpenVINO | Crash | Reported | `VariadicSplit` compilation failure on CPU ("Default output not supported") |
| #3 | OpenVINO | Crash | Reported | Crash triggered by `ReduceMax` with `uint8` inputs |

## 🤝 Acknowledgement

<!-- This project is built upon the excellent work of [NNSmith](https://github.com/seclab-ucr/nnsmith) and [PolyJuice](https://github.com/Monstermichl/PolyJuice). We thank the authors for their contributions to the community. -->

## 📄 License

Apache 2.0
