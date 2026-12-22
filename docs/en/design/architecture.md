# Architecture

This document describes the overall architecture, core components, compilation and execution flows, backend selection mechanism and common extension points of XLA-NPU, helping you quickly understand the internal design.

## 1. System Architecture Overview

XLA-NPU is the Ascend NPU backend of OpenXLA/XLA, located between the JAX runtime and the CANN software stack:

- Upward: loaded by JAX as a PJRT plugin, it receives the StableHLO/HLO computation graphs produced by `jax.jit()` compilation.
- Downward: it manages devices, streams, events and memory through the CANN Runtime, and completes operator or whole-graph compilation and execution through backends such as ACLNN, AFIR/Ascend-MLIR and Graph Engine.

Applicable scenarios and constraints:

- The current version is a **beta feature** mainly for the **inference scenario**.
- Only a single NPU card is supported and collective communication is not supported.
- Only whole-graph compilation with `jax.jit()` is supported.

![XLA-NPU architecture diagram](../figures/overview.svg)

## 2. Core Components

| Layer | Directory | Responsibility |
| --- | --- | --- |
| PJRT C API | `xla_npu/pjrt/c/` | Exports `pjrt_c_api_npu_plugin.so`, implements the PJRT C API and registers the plugin |
| PJRT clients | `xla_npu/pjrt/npu/`, `xla_npu/client/` | StreamExecutor-based PJRT clients, Platform, Compiler, TransferManager and ComputationPlacer |
| Devices and topology | `xla_npu/pjrt/plugin/` | Device description, topology and topology description implementations |
| GE/AIR path | `xla_npu/pjrt/air/` | `mair` dialect, StableHLO→GE conversion, GE graph execution and a standalone PJRT client |
| Service layer | `xla_npu/service/` | Compilation entry, HLO scheduling, IR emission, buffer allocation, executables and result handover |
| HLO optimization | `xla_npu/service/transform/` | NPU-specific pass pipelines: fusion, copy elimination, dynamic slice, GEMM swap and so on |
| Fusion backend | `xla_npu/service/convert_to_afir/` | HLO→AFIR→AscIR auto-fusion |
| Kernel description | `xla_npu/service/kernel/` | Custom fusion kernel configuration and compile-result description |
| Codegen / Thunk | `xla_npu/backend/codegen/`, `backend/runtime/` | Fused-operator emission, ACLNN thunks, custom kernel thunks and workspace memory pool |
| StreamExecutor | `xla_npu/stream_executor/` | NPU executor/stream/event/platform and AutoFuse kernel loading and launching |
| Common facilities | `xla_npu/common/` | Environment configuration, constants, aclTensor and shape conversion, operator description |
| CANN dependencies | `xla_npu/dependency/` | ACL/ACLNN/opapi API wrappers, CANN header files, external compiler dependencies and GE stubs |

## 3. Compilation and Execution Flow

The typical flow of a `jax.jit()` call in XLA-NPU is as follows:

1. **Frontend compilation**: JAX converts the Python computation graph into StableHLO/HLO and passes it to the XLA compilation pipeline.
2. **NPU-specific optimization**: XLA runs the passes in `xla_npu/service/transform/` at the HLO layer, including fusion identification, priority fusion, copy fusion, dynamic slice fusion, dynamic memcpy rewriting, GEMM operand swap and fusion renaming.
3. **Backend compilation**: `xla_npu/service/npu_compiler.cc` dispatches the HLO to ACLNN, AFIR/AscIR or GE/AIR based on the backend selected at compilation time.
4. **IR emission**: `npu_ir_emitter*` emits the HLO into a thunk sequence, and `xla_npu/backend/codegen/` performs fused-operator emission.
5. **Executable construction**: `npu_executable.cc` assembles the thunk sequence, buffer allocation and execution stream allocation to build the executable.
6. **Runtime execution**: the thunks in `xla_npu/backend/runtime/` are submitted to the NPU stream through `xla_npu/stream_executor/`. The ACLNN thunk calls ACLNN operators, and the custom kernel thunk loads and launches the AutoFuse kernel.
7. **Result handover**: `npu_transfer_manager.cc` handles Host/Device data transfer, and the PJRT client returns the results to JAX.

## 4. Two PJRT Execution Paths

XLA-NPU provides two optional PJRT execution paths:

- **StreamExecutor path**: `xla_npu/pjrt/npu/` is implemented based on the XLA StreamExecutor abstraction. It submits operators one by one or by fusion results to the NPU and is the default general-purpose path.
- **GE/AIR path**: `xla_npu/pjrt/air/` converts StableHLO into a GE graph through the `mair` dialect, and Graph Engine completes whole-graph compilation and execution. Select it at build time with `--npu-auto-fuse-backend=3` (see the 'Backend Selection' section below).

## 5. Backend Selection

The backend is selected at **build time** through `build/build.sh --npu-auto-fuse-backend=<n>` and written to the compilation macro `NPU_AUTO_FUSE_BACKEND` as a Bazel define:

| Value | Backend | Description |
| --- | --- | --- |
| `0` | ACLNN | Disables fusion and calls ACLNN operator by operator |
| `1` | AFIR/AscIR | HLO→AFIR→AscIR auto-fusion (default) |
| `2` | npuir | Uses the npuir backend |
| `3` | GE/AIR | StableHLO→`mair`→GE graph execution |

## 6. Fusion Mechanism

The fusion capability consists of the following parts:

- **Fusion whitelist**: `xla_npu/service/transform/npu_fusion_whitelist.h` defines the fusable operator set and matching rules.
- **Fusion pipeline**: `npu_fusion_pipeline.cc` and `npu_fusion_dispatch_pipeline.cc` organize the execution order of fusion passes.
- **Priority and copy fusion**: `npu_priority_fusion.cc` and `npu_copy_fusion.cc` reduce intermediate results and data movement while ensuring semantic correctness.
- **GEMM-related rewriting**: passes such as `npu_gemm_fusion_swap_operands.cc` adjust the layout and operands for matrix multiplication scenarios.
- **Auto-fusion backend**: `xla_npu/service/convert_to_afir/` converts fusion bodies into AscIR and generates Ascend C code through Ascend-MLIR, and `xla_npu/stream_executor/npu_auto_fuse_kernel.*` loads and launches the compilation artifacts.

## 7. Memory and Execution Streams

- **Buffer allocation**: `xla_npu/service/npu_buffer_allocations.cc` allocates and reuses HLO buffers.
- **Workspace memory pool**: `xla_npu/backend/runtime/npu_workspace_memory_pool.*` manages the runtime temporary memory of fused operators.
- **Execution stream assignment**: `npu_execution_stream_assignment.cc` maps thunks to streams, and `npu_latency_hiding_scheduler.cc` provides latency hiding scheduling.

## 8. Extension Points

Common development extension methods are as follows:

| Extension Goal | Recommended Entry |
| --- | --- |
| Add an HLO optimization pass | Implement it in `xla_npu/service/transform/` and register it in `npu_pipeline.cc` / `npu_fusion_pipeline.cc` |
| Extend the fused-operator set | Modify `xla_npu/service/transform/npu_fusion_whitelist.h` |
| Add an ACLNN operator mapping | Add it in `xla_npu/backend/runtime/npu_aclnn_thunk.cc` and `xla_npu/dependency/interface/acl_nn_op_interface.*` |
| Integrate a new compilation backend | Refer to `xla_npu/service/convert_to_afir/` and integrate it into the compilation-time macro and `npu_compiler.cc` |
| Adjust the GE/AIR graph conversion | Modify the dialect definitions and conversion logic under `xla_npu/pjrt/air/mair/` |

For a more complete directory description, see the 'Code and Directory Layout' section in the root [README_en.md](../../../README_en.md). For the development process and conventions, see the [contributing guide](../../../CONTRIBUTING_en.md).
