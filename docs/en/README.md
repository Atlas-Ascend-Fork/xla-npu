# Introduction

## Overview

**XLA-NPU** is an **XLA (Accelerated Linear Algebra) backend implementation** for Huawei Ascend NPU (Neural Processing Unit) hardware. By connecting to the OpenXLA/XLA open-source projects, this project integrates the XLA open-source ecosystem with the Huawei CANN (Compute Architecture for Neural Networks) software stack and connects to the JAX framework. The JAX runtime can directly load XLA-NPU, so models developed based on the JAX framework can run on Ascend NPUs, providing graph compilation acceleration for the inference scenario.

xla\_npu implements the OpenXLA PJRT runtime API and calls the Runtime APIs in the CANN software stack to manage devices, streams, events and memory, thereby driving the NPU device to run models. It also integrates compilation backends in the CANN ecosystem such as Graph Engine and AFIR to implement graph compilation. The JAX framework loads the XLA-NPU dynamic library (.so file) to connect to the NPU device and run JAX scripts and networks.

**Figure 1** XLA-NPU architecture diagram

![](./figures/overview.svg "XLA-NPU architecture diagram")<a id="fig1"></a>

## Usage Instructions

- **Usage scenario**: the current version of xla\_npu is a **beta feature** that focuses on model optimization in the **inference scenario**.

- **Applicable Products**:
  - Atlas A3 training products/Atlas A3 inference products
  - Atlas A2 training products/Atlas A2 inference products

- **Overall constraints**:
  - Currently only one NPU card is supported and collective communication is not supported.
  - Only whole-graph compilation with `jax.jit()` is supported.

## Supported JAX APIs

|JAX API|Constraint|
|--|--|
|jax.numpy.add|fp32 is supported.|
|jax.numpy.subtract|fp32 is supported.|
|jax.numpy.multiply|fp32 is supported.|
|jax.numpy.divide|fp32 is supported.|
|jax.numpy.tanh|fp32 is supported.|
|jax.numpy.sin|fp32 is supported.|
|jax.numpy.cos|fp32 is supported.|
|jax.numpy.exp|fp32 is supported.|
|jax.lax.rsqrt|fp32 is supported.|
|jax.numpy.negative|fp32 is supported.|
|jax.numpy.maximum|fp32 is supported.|
|jax.numpy.concatenate|fp32 is supported.|
|jax.numpy.transpose|fp32 is supported.|
|jax.lax.slice|fp32 is supported.|
|jax.numpy.max|fp32 is supported.|
|jax.numpy.sum|fp32 is supported.|

> Description: examples/ops also defines test cases for operators such as Dot, Gather, Compare, Select and And. They are skipped during execution because their corresponding HLO opcodes are not yet implemented in the NPU backend (see the description of `_UNSUPPORTED_OPS` in examples/ops/config.py), so they are not listed in the preceding table.

## Demo

For model and single-operator test case samples, see [demo](../../examples/README_en.md).

## FAQ

### Error "ModuleNotFoundError: No module named 'runtime'" reported when running a test case with the afir fusion backend

**Problem cause:**
The environment variable ASCEND_MLIR_PYTHON_PATH points to an incorrect or invalid path.
**Solution:**
Before running the test case, run the following command again:

```bash
export ASCEND_MLIR_PYTHON_PATH=/path/to/xla-npu/xla_npu/dependency/external/afir/Ascend-MLIR/python
```

Replace `/path/to/xla-npu` with the actual path of the xla-npu repository.
