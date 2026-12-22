# pre-commit Guide

## 1 Background

This guide describes how to use the pre-commit capability deployed in the repository locally (mainly including code formatting and the OAT scan capability).

## 2 Function Overview

1. After pre-commit is installed, code formatting and the OAT check are automatically performed before each git commit.

2. Compliance issues block the commit and prompt you to fix them. The blocking does not force the fix, and the fix can be ignored.

## 3 Using pre-commit as a Community Contributor

### 3.1 pre-commit Installation Steps

Step 1: Install the pre-commit framework

```bash
# Use pip (recommended)
pip install pre-commit

# Verify the installation
pre-commit --version
# Output: pre-commit 3.x.x
```

**Windows users**: ensure that Python and pip have been installed.

Step 2: Enter the project directory

```bash
cd /path/to/your/project

# For example
cd d:\complianceRepo\CANN
```

Step 3: Install Git hooks

```bash
# Run in the project root directory
pre-commit install
```

Step 4: Verify the installation (optional)

```bash
# Test the hook (does not actually commit)
git commit --allow-empty -m "test pre-commit"
```

Afterwards, code formatting and the OAT check are automatically performed before each commit.

### 3.2 OAT Guide

**OAT (Open Source Audit Tool)** is an open-source compliance check tool automatically integrated into the Git commit process.

#### 3.2.1 Check Items

**File type check** - Prohibits committing binary files (.so, .dll, .exe and so on)
**License header check** - Verifies that source code files contain compliant license declarations

#### 3.2.2 Key Features

- **Incremental check** - Checks only files to be committed. It is fast (< 5 seconds)
- **Automatic triggering** - Runs automatically on each `git commit`
- **Detailed reports** - Automatically generates the `result.txt` summary and the full report
- **Zero configuration** - Java and Maven are automatically installed (Linux/macOS)
- **Cross-platform** - Windows/Linux/macOS are all supported

#### 3.2.3 Required Software

| Software | Version Requirement | Purpose | Installation Method |
| ------ | --------- | ------ | ---------- |
| **Java** | JRE 8+ | Runs OAT | **Automatic installation** (Linux/macOS)<br> Manual installation (Windows) |
| **Maven** | 3.5+ | Packages OAT | **Automatic installation** (Linux/macOS)<br> Manual installation (Windows) |
| **Git** | 2.0+ | Version control | Usually installed |
| **pre-commit** | 2.0+ | Hook framework | `pip install pre-commit` |

#### 3.2.4 Automatic Installation Support

| Platform | Java | Maven | Package Manager | First Installation Time |
| ------ | ------ | ------- | --------- | ------------- |
| **Linux (Ubuntu/Debian)** | Automatic | Automatic | apt | 5-8 minutes |
| **Linux (CentOS/RHEL)** | Automatic | Automatic | yum | 5-8 minutes |
| **macOS** | Automatic | Automatic | Homebrew | 8-10 minutes |
| **Windows** | Manual | Manual | - | Manual installation required |

#### 3.2.5 Important: Environment Issues Are Automatically Skipped

**Friendly design**: if Java/Maven cannot be installed or an environment issue occurs, the OAT check is **automatically skipped** and the commit continues.

**Scenarios that are automatically skipped**

| Scenario | Behavior | Prompt |
| ------ | ------ | ------ |
| Java/Maven not installed (Windows) | Skips the check and allows the commit | Provides manual installation instructions |
| Automatic Java/Maven installation fails | Skips the check and allows the commit | Prompts the manual installation method |
| Maven packaging fails | Skips the check and allows the commit | Provides solutions |
| The OAT scan fails to run | Skips the check and allows the commit | Prompts repackaging |

**Scenarios that still block the commit**

| Scenario | Behavior | Reason |
| ------ | ------ | ------ |
| **Binary files are found** | Blocks the commit | A real compliance issue |
| **License header missing/incorrect** | Blocks the commit | A real compliance issue |

**Example prompt when the check is skipped**

```text
[OAT] *The Windows system cannot automatically install Java*
[OAT] *Download and install it manually:*
  ... *(installation steps)* ...

[OAT] *Skipping the OAT check and continuing the commit...*
[OAT] *It is recommended that you run the check again after Java is installed*
```

**Running the check manually afterwards**

After the environment is configured, run the check manually:

```bash
# Recommended method
pre-commit run oat-check

# Or run the script directly
bash scripts/oat_check.sh
```

#### 3.2.6 Compliance Issues (Blocking the Commit)

**Important**: the following issues **block the commit** and must be fixed.

**1) Invalid file type found**

**Scenario**: you try to commit binary files (.so, .dll, .exe and so on).

**Output**:

```text
====================================================================
  *Compliance issues found*
====================================================================

[OAT] Found 1 compliance issue(s):
  - Invalid File Type: 1
  - License Header Invalid: 0

[OAT] Details saved to: oat_reports/single/result.txt
[OAT] Please check the report and fix the issues.

To view the summary:
  cat oat_reports/single/result.txt

To skip this check temporarily:
  git commit --no-verify
```

**Behavior**: **blocks the commit and must be fixed**

**View details**:

```bash
cat oat_reports/single/result.txt
```

**Example report content**:

```text
===================================
OAT Scan Result Summary
===================================
Scan Time: 2026-03-25 14:30:15
Project: CANN
Files Checked: 1

-----------------------------------
Invalid File Type Total Count: 1
lib/libtest.so: BINARY_FILE_TYPE

-----------------------------------
License Header Invalid Total Count: 0

===================================
Full report: oat_reports/single/PlainReport_CANN.txt
===================================
```

**Solution**:

```bash
# Method 1: Remove the binary files
git reset HEAD lib/libtest.so

# Method 2: Add the binary files to .gitignore
echo "*.so" >> .gitignore
echo "*.dll" >> .gitignore
echo "*.exe" >> .gitignore

# Commit again
git add .gitignore
git commit -m "update: add binary files to gitignore"
```

**2) Invalid license header**

**Scenario**: a source code file lacks a license header or the license header format is incorrect.

**Output**:

```text
====================================================================
  *Compliance issues found*
====================================================================

[OAT] Found 2 compliance issue(s):
  - Invalid File Type: 0
  - License Header Invalid: 2

[OAT] Details saved to: oat_reports/single/result.txt
```

**Behavior**: **blocks the commit and must be fixed**

**View details**:

```bash
cat oat_reports/single/result.txt
```

**Example report content**:

```text
===================================
OAT Scan Result Summary
===================================

-----------------------------------
Invalid File Type Total Count: 0

-----------------------------------
License Header Invalid Total Count: 2
src/main.cpp: MISSING_LICENSE_HEADER
src/utils.cpp: MISSING_LICENSE_HEADER

===================================
```

**Solution**:

Add the license header at the top of the file, for example Apache License 2.0:

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
```

**Commit again**:

```bash
git add src/main.cpp src/utils.cpp
git commit -m "fix: add license headers"
```

---

#### 3.2.7 Viewing Reports

**Report file location**

| Report Type | File Path | Content |
|---------|---------|------|
| **Summary report** | `oat_reports/single/result.txt` | Summary of key issues |

**View commands**

```bash
# View the report
cat oat_reports/single/result.txt

# View in an editor
code oat_reports/single/result.txt
vim oat_reports/single/result.txt
```

**Summary report content**

```text
===================================
OAT Scan Result Summary
===================================
Scan Time: 2026-03-25 14:30:15
Project: CANN
Files Checked: 3

-----------------------------------
Invalid File Type Total Count: 0

-----------------------------------
License Header Invalid Total Count: 0

===================================
Full report: oat_reports/single/PlainReport_CANN.txt
===================================
```

#### 3.2.8 Environment Issues

**1) Java not installed (automatic installation on Linux/macOS)**

**Scenario**: Java is not installed on the system during the first commit.

**Output**:

```text
====================================================================
  *Java is not installed - attempting automatic installation*
====================================================================

[OAT] *Java is not installed on the system. Starting automatic installation...*
[OAT] *Installing OpenJDK 11 with apt...*
[OAT] [OK] *OpenJDK 11 is installed successfully*
```

**Handling**: automatic installation. The sudo password may be required.

---

**2) Java not installed (manual installation on Windows)**

**Scenario**: the Windows system cannot automatically install Java.

**Output**:

```text
[OAT] *The Windows system cannot automatically install Java*
[OAT] *Download and install it manually:*

  1. *Visit:* https://adoptium.net/
  2. *Download:* Eclipse Temurin JRE 11 (x64)
  3. *Restart Git Bash after the installation*
  4. *Verify:* java -version

[OAT] *Skipping the OAT check and continuing the commit...*
[OAT] *It is recommended that you run the check again after Java is installed*
```

**Behavior**: **skips the check and allows the commit**

**Follow-up operations**:

1. Install Java manually as prompted
2. Restart the terminal
3. Run `pre-commit run oat-check` to verify the environment

---

**3) Automatic Java installation fails**

**Scenario**: automatic Java installation fails on Linux/macOS.

**Output**:

```text
[OAT] [ERROR] *Automatic installation failed*

[OAT] *Automatic installation failed. Skipping the OAT check*

*Manual installation methods:*
  Linux:   sudo apt install openjdk-11-jre
  macOS:   brew install openjdk@11
  Windows: https://adoptium.net/

[OAT] *Continuing the commit (no compliance check performed)...*
[OAT] *Run the following again after Java is installed:* pre-commit run oat-check
```

**Behavior**: **skips the check and allows the commit**

**Possible causes**:

- Network connection issues
- The package manager is not configured
- Insufficient permissions
- Homebrew is not installed on macOS

**Solution**:

```bash
# Linux
sudo apt update
sudo apt install openjdk-11-jre

# macOS - Install Homebrew first
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install openjdk@11

# Verify
java -version

# Run the check manually
pre-commit run oat-check
```

---

**4) Maven not installed (automatic installation on Linux/macOS)**

**Scenario**: Maven is not installed on the system during the first commit.

**Output**:

```text
====================================================================
  *Maven is not installed - attempting automatic installation*
====================================================================

[OAT] *Installing Maven with apt...*
[OAT] [OK] *Maven is installed successfully*
```

**Handling**: automatic installation. The sudo password may be required.

---

**5) Maven not installed (manual installation on Windows)**

**Scenario**: the Windows system cannot automatically install Maven.

**Output**:

```text
[OAT] *The Windows system cannot automatically install Maven*
[OAT] *Download and install it manually:*

  1. *Visit:* https://maven.apache.org/download.cgi
  2. *Download:* apache-maven-3.x.x-bin.zip
  3. *Extract it to* C:\Program Files\apache-maven-3.x.x
  4. *Add it to the system PATH*
  5. *Restart Git Bash*
  6. *Verify:* mvn -version

[OAT] *Skipping the OAT check and continuing the commit...*
[OAT] *It is recommended that you run the check again after Maven is installed*
```

**Behavior**: **skips the check and allows the commit**

**Follow-up operations**: install Maven manually as prompted and then run `pre-commit run oat-check`

---

**6) Maven packaging fails**

**Scenario**: Maven fails to package the OAT JAR.

**Output**:

```text
====================================================================
  *Maven packaging failed*
====================================================================

[OAT] *The OAT JAR cannot be packaged. Skipping the OAT check*

*Possible causes:*
  1. *Maven configuration issues*
  2. *Network connection issues (dependencies cannot be downloaded)*
  3. *pom.xml configuration errors*

*Suggested solutions:*
  1. *Package manually:*
     cd ../tools_oat
     mvn clean package -DskipTests

  2. *Configure a Maven mirror (for networks in China):*
     *Edit ~/.m2/settings.xml to add the Aliyun mirror*

[OAT] *Continuing the commit (no compliance check performed)...*
[OAT] *Run the following after the packaging issue is fixed:* pre-commit run oat-check
```

**Behavior**: **skips the check and allows the commit**

**Solution**:

**Method 1: Package manually**

```bash
cd ../tools_oat
mvn clean package -DskipTests

# Check the output. You should see BUILD SUCCESS
```

**Method 2: Configure the Aliyun mirror (for networks in China)**

```bash
mkdir -p ~/.m2
cat > ~/.m2/settings.xml <<'EOF'
<settings>
  <mirrors>
    <mirror>
      <id>aliyun</id>
      <mirrorOf>central</mirrorOf>
      <name>Aliyun Maven Mirror</name>
      <url>https://maven.aliyun.com/repository/public</url>
    </mirror>
  </mirrors>
</settings>
EOF

# Package again
cd ../tools_oat
mvn clean package -DskipTests
```

**Method 3: Obtain the JAR from the team**

```bash
# If the team already has a compiled JAR, copy it directly
# Copy the JAR file to the ../tools_oat/target/ directory
```

**Verify the fix**:

```bash
pre-commit run oat-check
```

---

**7) tools_oat cloning fails**

**Output**:

```text
[OAT] tools_oat not found. Cloning...
[OAT] [ERROR] Failed to clone tools_oat.
[OAT] You can manually clone from: https://gitcode.com/openharmony-sig/tools_oat.git
```

**Cause**: network connection issues.

**Solution**:

```bash
# Method 1: Check the network
ping gitcode.com

# Method 2: Clone manually
cd ..
git clone https://gitcode.com/openharmony-sig/tools_oat.git

# Method 3: Configure a proxy
git config --global http.proxy http://proxy.example.com:8080

# Method 4: Copy from a team member
# Ask a colleague who has cloned it to package the tools_oat folder for you
```

---

**8) The OAT scan fails to run**

**Scenario**: the OAT JAR fails to run.

**Output**:

```text
====================================================================
  *The OAT scan fails to run*
====================================================================

[OAT] *The scan failed. Skipping the OAT check*

*Possible causes:*
  1. *The JAR file is corrupted*
  2. *Incompatible Java version*
  3. *OAT configuration issues*

*Suggested solutions:*
  1. *Delete and repackage the JAR:*
     rm ../tools_oat/target/ohos_ossaudittool-*.jar
     cd ../tools_oat && mvn clean package -DskipTests

  2. *Check the Java version (Java 8+ required):*
     java -version

[OAT] *Continuing the commit (no compliance check performed)...*
[OAT] *Run the following after the scan issue is fixed:* pre-commit run oat-check
```

**Behavior**: **skips the check and allows the commit**

**Solution**:

```bash
# Step 1: Delete the old JAR
rm ../tools_oat/target/ohos_ossaudittool-*.jar

# Step 2: Package again
cd ../tools_oat
mvn clean package -DskipTests

# Step 3: Verify the JAR
ls -lh target/ohos_ossaudittool-*.jar

# Step 4: Run the check
cd -
pre-commit run oat-check
```
