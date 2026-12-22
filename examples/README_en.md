# Sample Run Verification

English | [简体中文](./README.md)

After you install XLA-NPU, verify XLA-NPU functions with the samples in this directory. This repository provides basic operator tests and model inference samples, as described below.

## Sample List

| Directory | Description |
| -------- | -------- |
| [ops](./ops) | JAX basic operator test sample, supporting comparison between CPU and NPU execution results and covering operators such as Add, Tanh, Multiply and Divide |
| [mmoe](./mmoe) | MMOE (Multi-gate Mixture-of-Experts) model inference sample, demonstrating the inference performance of a multi-task learning model on the NPU |
| [qwen](./qwen) | Qwen2 model inference sample, demonstrating the inference performance of a large language model on the NPU |
| [common](./common) | Common utility module, containing the base runner, configuration management and result comparison tools |
| output | Output directory of sample runs, storing the execution result files of CPU and NPU |

## Directory Structure

```text
examples/
├── common/          # Common utility module
│   ├── base_runner.py   # Base runner class
│   ├── config.py        # Common configuration
│   └── utils.py         # Utility functions
├── ops/             # Basic operator test sample
│   ├── main.py          # Main entry
│   ├── config.py        # Operator configuration
│   ├── run_cpu.py       # CPU run script
│   ├── run_npu.py       # NPU run script
│   └── utils.py         # Utility functions
├── mmoe/            # MMOE model sample
│   ├── main.py          # Main entry
│   ├── model.py         # Model definition
│   ├── config.py        # Model configuration
│   ├── init_params.py   # Parameter initialization
│   ├── run_cpu.py       # CPU run script
│   ├── run_npu.py       # NPU run script
│   ├── utils.py         # Utility functions
│   └── show_result.py   # Result display
├── qwen/            # Qwen2 model sample
│   ├── main.py          # Main entry
│   ├── model.py         # Model definition
│   ├── config.py        # Model configuration
│   ├── init_params.py   # Parameter initialization
│   ├── run_cpu.py       # CPU run script
│   ├── run_npu.py       # NPU run script
│   └── utils.py         # Utility functions
└── output/          # Output directory
    ├── ops/             # ops sample output
    ├── mmoe/            # mmoe sample output
    └── qwen/            # qwen sample output
```

## Quick Start

### Environment Preparation

1. Ensure that XLA-NPU has been installed. For details, see [INSTALL_GUIDE.md](../INSTALL_GUIDE_en.md) in the project root directory
2. Set the environment variables required for running. For details, see [README.md](../README_en.md) in the project root directory
3. By default, `NPU_LIBRARY_NAME` in `common/config.py` automatically concatenates the plugin path through the environment variable `XLA_NPU_ROOT_DIR`, so no manual modification is needed. To customize the value, change it to the actual path of the xla-npu build artifacts. (After you run `source ./build/xla_npu_env` to set the environment variables, no manual modification is needed. For details, see [README.md](../README_en.md).)
4. Install the Python dependencies required by the MMOE/QWEN model samples:

   ```bash
   pip install flax==0.12.4
   ```

5. Different compilation backends support model samples differently. Before building, select `--npu-auto-fuse-backend` by referring to [INSTALL_GUIDE.md](../INSTALL_GUIDE_en.md).

### Run the Operator Test Sample

```bash
cd ops
python main.py
```

Optional parameters:

- `--num-runs N`: sets the number of runs. The default value is 1
- `--skip-cpu`: skips CPU execution and runs only on the NPU
- `--skip-npu`: skips NPU execution and runs only on the CPU
- `--cleanup`: cleans up temporary files after the test is complete

### Run the MMOE Model Sample

```bash
cd mmoe

# On the first run, if the model_params.npz file does not exist in the examples/mmoe/ directory, initialize the model parameters
python main.py --init

# Subsequent runs
python main.py
```

Optional parameters:

- `--num-runs N`: sets the number of runs. The default value is 1
- `--skip-cpu`: skips CPU execution and runs only on the NPU
- `--skip-npu`: skips NPU execution and runs only on the CPU
- `--init`: initializes the model parameters
- `--cleanup`: cleans up temporary files after the test is complete

### Run the Qwen2 Model Sample

```bash
cd qwen

# On the first run, if the model_params.npz file does not exist in the examples/qwen/ directory, initialize the model parameters
python main.py --init

# Subsequent runs
python main.py
```

Optional parameters:

- `--num-runs N`: sets the number of runs. The default value is 1
- `--skip-cpu`: skips CPU execution and runs only on the NPU
- `--skip-npu`: skips NPU execution and runs only on the CPU
- `--init`: initializes the model parameters
- `--cleanup`: cleans up temporary files after the test is complete

## Result Comparison

After a sample run, the CPU and NPU execution results are automatically compared, and the following is output:

- Execution time statistics
- Result difference analysis (maximum absolute error, maximum relative error and so on)
- Test result status (pass/fail)

## Precautions

1. Ensure that the NPU device is available before you run NPU samples;
2. The input and output data of model execution are saved in the `examples/output/` directory by default (automatically generated after the test cases are executed) and can be cleaned up with --cleanup.
