# XLA-NPU Installation Guide

## Overview

This document describes how to install XLA-NPU using the `build.sh` script.

## System Requirements

### Mandatory Requirements

- **Python >= 3.11** (3.11 recommended): must be installed in advance (bundled with the system, installed with apt, or a conda environment)
- **Basic tools**: `wget`, `curl`, `git`, `tar`, `xz`, `cmake`, `g++`
- **Disk space**: at least 10GB of free space

### Recommended Configuration

- Memory: at least 8GB
- CPU: multi-core processor (the script automatically uses all available cores)

## Pre-installation Preparation

### 1. Install Python

#### Method 1: Use conda (recommended)

```bash
# Create a new environment
conda create -n xla-npu python=3.11
conda activate xla-npu

# Verify the installation
python --version
```

#### Method 2: Use a system package manager

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install python3.11 python3-pip

# Verify the installation
python3.11 --version
```

### 2. Install basic tools

```bash
sudo apt-get update
sudo apt-get install -y wget curl git tar xz-utils build-essential cmake
```

### 3. Clone the xla-npu repository

```bash
git clone https://gitcode.com/cann/xla-npu.git /path/to/xla-npu
```

## Installation Steps

### 1. Enter the installation script directory

```bash
cd /path/to/xla-npu/build
```

### 2. Grant the execute permission to the script

```bash
chmod +x build.sh
```

### 3. Run the installation script

```bash
./build.sh ${action} --npu-auto-fuse-backend=${backend}
```

Alternatively, if you use a conda environment:

```bash
conda activate xla-npu
./build.sh ${action} --npu-auto-fuse-backend=${backend}
```

Here `xla-npu` is the conda environment name (the environment created in the "Pre-installation Preparation" section), not a script parameter.

- ${action}: the script command. The values are as follows:
  - install: installs the component. Repeated installation is not supported by default. To install repeatedly, set the environment variable FORCE_REINSTALL to 1, for example: export FORCE_REINSTALL=1.
  - uninstall: uninstalls the component. A second confirmation is required by default. To skip the second confirmation, set the environment variable FORCE_UNINSTALL to 1, for example: export FORCE_UNINSTALL=1.
  - help: displays the help information of the commands supported by the build.sh script.

- --npu-auto-fuse-backend=`${backend}`: the compilation option. It is supported only when `${action}` is install and is optional. The values of `${backend}` are as follows:
  - 0: disables fusion and uses only aclnn for execution
  - 1 (default): uses the afir backend and does not support running the Qwen2 sample in `examples/qwen`
  - 2: uses the npuir backend
  - 3: uses the ge backend

- Description of other installation environment variables:
  - PARALLEL_JOBS: the number of parallel compilation tasks. The default value is the number of CPU cores. Optional. For example: export PARALLEL_JOBS=4.

### 4. Verify the XLA-NPU build artifacts

```bash
cd /path/to/xla-npu
ls -lh build/code/xla/bazel-bin/xla/xla_npu/pjrt/c/pjrt_c_api_npu_plugin.so
```

### 5. Set environment variables

```bash
source build/xla_npu_env
```

## FAQ

### 1. The Python version does not meet the requirement

**Error message**:

```text
*Python version does not meet the requirement (>= 3.11 is required, 3.9.x detected)*
```

**Solution**:

```bash
# Install with conda
conda install python=3.11

# Or install with apt (Ubuntu 22.04+)
sudo apt-get install python3.11
```

### 2. Insufficient memory during compilation

**Error message**:

```text
java.lang.OutOfMemoryError: Java heap space
```

**Solution**:

Reduce the number of parallel compilation tasks:

```bash
PARALLEL_JOBS=4 ./build.sh install
```

### 3. Permission issues

**Error message**:

```text
*Failed to create directory*: Permission denied
```

**Solution**:

```bash
# Ensure that you have the write permission on the working directory
sudo chown -R $USER:$USER /path/to/xla-npu

# Or run the script with sudo (not recommended)
sudo ./build.sh install
```

### 4. Missing dependencies at runtime in the ge backend scenario

**Error message**:

```text
INTERNAL: Failed to initialize GE.
```

**Solution**:

Install the dependency packages:

```bash
pip install decorator==5.2.1
pip install sympy==1.14.0
pip install attrs==25.4.0
```

## Uninstallation

```bash
cd /path/to/xla-npu/build
./build.sh uninstall
```

---

**Note**: The installation script is optimized for networks in China and uses Huawei Cloud mirror sources to accelerate download. To use other mirror sources, modify the mirror configuration in the script.
