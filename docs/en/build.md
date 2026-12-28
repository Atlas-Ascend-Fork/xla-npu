# Build and Verification

This document describes the dependency preparation, one-click build, runtime environment variable configuration and sample verification process of XLA-NPU. Before installation, ensure that the matching version of the Ascend CANN software stack has been installed.

## 1. Environment Requirements

### Mandatory Requirements

- **Python >= 3.11** (3.11 recommended): must be installed in advance (bundled with the system, installed with apt, or a conda environment).
- **Basic tools**: `wget`, `curl`, `git`, `tar`, `xz`, `cmake`, and `g++`.
- **Disk space**: at least 10 GB of free space.
- **CANN software stack**: provides runtime and compilation APIs such as ACL, ACLNN and GE.

### Recommended Configuration

- Memory: at least 8 GB.
- CPU: a multi-core processor (the script uses all available cores by default).

## 2. Obtaining the Code

```bash
git clone https://gitcode.com/cann/xla-npu.git /path/to/xla-npu
```

## 3. One-Click Build

### 3.1 Running the Build Script

```bash
cd /path/to/xla-npu/build
chmod +x build.sh
./build.sh install
```

`build.sh` downloads JDK, Bazel and XLA in sequence, symlinks `xla_npu/` into the XLA workspace, compiles the PJRT plugin with Bazel, and generates the runtime environment file `build/xla_npu_env`.

### 3.2 Build Command

```bash
./build.sh [command] [option]
```

| Command | Description |
| --- | --- |
| `install` | Runs the complete installation (default) |
| `uninstall` | Uninstalls XLA-NPU |
| `help` | Displays help information |

### 3.3 Backend Options

`--npu-auto-fuse-backend=<n>` selects the compilation-time backend and is valid only for `install`:

| Value | Description |
| --- | --- |
| `0` | Disables fusion and uses only ACLNN to execute operators one by one |
| `1` | Uses the AFIR/AscIR auto-fusion backend (default) |
| `3` | Uses the GE/AIR backend |

Example:

```bash
./build.sh install --npu-auto-fuse-backend=3
```

> Different backends support the `mmoe` and `qwen` model samples differently. For details, see [Install and uninstall guide](../../INSTALL_GUIDE_en.md).

### 3.4 Common Environment Variables

| Environment Variable | Description |
| --- | --- |
| `PARALLEL_JOBS` | Number of parallel compilation tasks. The default value is the number of CPU cores, for example `export PARALLEL_JOBS=4` |
| `FORCE_REINSTALL` | Forces all installation steps to run again when set to `1`, skipping checkpoint-based resume |
| `FORCE_UNINSTALL` | Uninstallation does not require a second confirmation when set to `1` |
| `INSTALL_DIR` | Custom installation root directory. The default value is the repository root directory |

## 4. Build Artifacts

After the build is complete, check the following artifacts:

```bash
cd /path/to/xla-npu
ls -lh build/code/xla/bazel-bin/xla/xla_npu/pjrt/c/pjrt_c_api_npu_plugin.so
ls -lh build/xla_npu_env
```

- `pjrt_c_api_npu_plugin.so`: the PJRT C API plugin. JAX connects to the NPU through this dynamic library.
- `xla_npu_env`: the runtime environment variable file. Repeated builds do not overwrite its existing content.

## 5. Runtime Environment Variables

### 5.1 Loading the Environment

```bash
# Configure CANN environment variables
source /usr/local/Ascend/cann/set_env.sh

# When a custom installation path is used
source ${ASCEND_INSTALL_PATH}/cann/set_env.sh

# Load the XLA-NPU runtime environment variables
source /path/to/xla-npu/build/xla_npu_env
```

`xla_npu_env` configures the following variables by default, so you do not need to set them manually:

- `XLA_NPU_ROOT_DIR`: root directory of the XLA-NPU repository.
- `ASCEND_MLIR_PYTHON_PATH`: Python directory of the in-repository Ascend-MLIR.
- `NPU_AUTO_FUSE_COMPILE_ARTIFACT_ROOT_DIR`: root directory of fused-operator compilation artifacts. Each compilation creates a subdirectory named with a timestamp under it.

### 5.2 Mandatory Configuration

- `SOC_VERSION`: identifies the actual NPU chip version, for example `Ascend910B1`. For how to query it, see [acl API](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/API/appdevgapi/aclpythondevg_01_0009.html).

### 5.3 Optional Configuration

- `ASCEND_OPP_PATH`: in some CANN installations, OPP is not located in `$ASCEND_HOME_PATH/opp`. Point this variable to the actual directory (for example `.../ascend-toolkit/<version>/opp`). Otherwise, ACLNN operators may return `561103`.
- `USE_OLD_CANN_STYLE=true`: required only when the AFIR fusion backend is used and CANN is earlier than or equal to 8.5.0. Do not set it for CANN 9.0.0 or later.
- `XLA_NPU_LOG_LEVEL`: log level. The values are `DEBUG`/`0`, `INFO`/`1`, `WARN`/`2` and `ERROR`/`3`. The default value is `INFO`.

## 6. Verification

### 6.1 JAX Backend Discovery

```python
import os
import jax
import jax.numpy as jnp
import numpy as np

PLATFORM_NAME = 'npu'
LIBRARY_PATH = '/path/to/xla-npu/build/code/xla/bazel-bin/xla/xla_npu/pjrt/c/pjrt_c_api_npu_plugin.so'
os.environ['PJRT_NAMES_AND_LIBRARY_PATHS'] = f"{PLATFORM_NAME}:{LIBRARY_PATH}"
os.environ['JAX_PLATFORMS'] = PLATFORM_NAME

import jax.lib.xla_client

print(f"JAX Default Backend: {jax.default_backend()}")
print(f"Available Devices: {jax.devices()}")

x = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
y = jax.jit(lambda x: jnp.tanh(x))(x)
print(f"Result: {y.block_until_ready()}")
```

If `jax.default_backend()` outputs `npu`, the plugin is loaded successfully.

### 6.2 Running Samples

```bash
# Operator tests
cd /path/to/xla-npu/examples/ops
python main.py

# MMOE model sample
cd /path/to/xla-npu/examples/mmoe
python main.py --init
python main.py

# Qwen2 model sample
cd /path/to/xla-npu/examples/qwen
python main.py --init
python main.py
```

The samples automatically compare the CPU and NPU execution results. For detailed parameters, see [Sample run verification](../../examples/README_en.md).

> Note: The default AFIR backend (`--npu-auto-fuse-backend=1`) does not support the Qwen2 sample. Rebuild with `--npu-auto-fuse-backend=3` before running it.

## 7. Uninstallation

```bash
cd /path/to/xla-npu/build
./build.sh uninstall
```

## 8. FAQ

### 8.1 The Python version does not meet the requirement

Error message:

```text
*Python version does not meet the requirement (>= 3.11 required)*
```

Solution:

```bash
# Install with conda
conda install python=3.11

# Or install with apt (Ubuntu 22.04+)
sudo apt-get install python3.11
```

### 8.2 Insufficient memory during compilation

Error message:

```text
java.lang.OutOfMemoryError: Java heap space
```

Reduce the number of parallel compilation tasks:

```bash
PARALLEL_JOBS=4 ./build.sh install
```

### 8.3 Permission issues

Error message:

```text
*Failed to create directory*: Permission denied
```

Solution:

```bash
sudo chown -R $USER:$USER /path/to/xla-npu
```

### 8.4 Missing dependencies at runtime in the GE backend scenario

Error message:

```text
INTERNAL: Failed to initialize GE.
```

Install the dependency packages:

```bash
pip install decorator==5.2.1
pip install sympy==1.14.0
pip install attrs==25.4.0
```

### 8.5 AFIR backend error `No module named 'runtime'`

Problem cause: the environment variable `ASCEND_MLIR_PYTHON_PATH` points to an incorrect or invalid path.

Solution: reload `build/xla_npu_env`, or manually export the correct path:

```bash
export ASCEND_MLIR_PYTHON_PATH=/path/to/xla-npu/xla_npu/dependency/external/afir/Ascend-MLIR/python
```
