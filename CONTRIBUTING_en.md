# Contributing Guide

Welcome to the development and contribution of XLA-NPU. Before you submit an Issue or Pull Request, read this guide and the [CANN community contribution process](https://gitcode.com/cann/community) to learn about the code of conduct, CLA agreement signing and the open-source contribution process.

## 1. Submitting an Issue

Select an appropriate [Issue template](.gitcode/ISSUE_TEMPLATE) based on the problem type:

| Template | Applicable Scenario |
| --- | --- |
| `bug-report.yml` | Bug reports: build failures, runtime errors, accuracy problems and so on |
| `feature-request.yml` | Suggestions on new features or capability enhancements |
| `documentation.yml` | Document errors, missing content or unclear descriptions |
| `question.yml` | Usage consultation and Q&A |
| `request-for-comments.yml` | Comments on design proposals or major changes |

In the Issue, provide reproduction steps, environment information (CANN version, JAX version and chip model), logs and expected results as much as possible.

## 2. Contribution Process

1. Fork the repository and create a personal branch.
2. Complete the code or document modification and verify it locally.
3. Run `pre-commit run` to ensure that the style and compliance checks pass.
4. Submit a Pull Request and fill in the background, solution and verification results following the [PR template](.gitcode/PULL_REQUEST_TEMPLATE.en-US.md).
5. Wait for the CI pipeline and code review to pass.
6. The committer approves the review and merges the code.

Pay attention to the following when you submit a PR:

1. The PR description must describe the business background, purpose of the change and verification method.
2. Before you commit, use pre-commit to complete code formatting and the OAT compliance check. For details, see the [pre-commit guide](docs/en/precommit_guide.md).
3. For changes involving new capabilities, external API modifications, build process modifications or major refactoring, it is recommended that you discuss the solution in an Issue first to avoid invalid development.
4. Follow the existing code style of the project: use `clang-format` for C/C++, follow the style of existing files for Python, and follow common `shellcheck` conventions for Shell scripts.
5. One PR should do one thing only. Avoid mixing unrelated changes, and keep the commit history clear and readable.

## 3. Pre-Submission Checklist

### 3.1 Code Style

```bash
pip install pre-commit
pre-commit run
```

`pre-commit` runs `clang-format` and the OAT open-source compliance check.

### 3.2 License Header

New source files must contain the Apache License 2.0 license header consistent with the repository. For the format, refer to existing files in the same directory. For the open-source compliance configuration, see [OAT.xml](OAT.xml).

### 3.3 Shell Scripts

- Use `set -e` to prevent errors from being silently ignored.
- Check the return value after `cd`: `cd path || { echo "error"; exit 1; }`.
- Keep each function short and focused on a single responsibility.
- When processing files in a loop, explicitly output information such as `FAILED` in failure scenarios.

### 3.4 Documentation

- Update the related documents for user-visible changes (`README.md`, `README_en.md`, `docs/`, `examples/README.md` and so on).
- Commands, paths and environment variables in documents must be consistent with the code.
- Register new documents in [docs/README.md](docs/README_en.md).

## 4. Commit Convention

Commit messages use the `<type>: <subject>` format:

| Type | Description | Example |
| --- | --- | --- |
| `feat` | New feature | `feat: add gather lowering for afir backend` |
| `fix` | Bug fix | `fix: correct aclnn permute result handoff` |
| `docs` | Document modification | `docs: restructure README and add build guide` |
| `style` | Style adjustment that does not affect logic | `style: apply clang-format` |
| `refactor` | Refactoring that adds no features or fixes no bugs | `refactor: split fusion pipeline` |
| `perf` | Performance optimization | `perf: reuse compiled fusion artifacts` |
| `test` | Test-related | `test: expand ops coverage` |
| `chore` | Build, dependency or tool adjustments | `chore: update pre-commit hooks` |
| `ci` | CI configuration adjustments | `ci: add OAT check stage` |

Before merging, it is recommended that you squash invalid commits with `git rebase` to keep the commit history clean.

## 5. CI Check Items

| Check Item | Description | Local Verification |
| --- | --- | --- |
| `clang-format` | C/C++ code style | `clang-format -i <file>` |
| `OAT` | Open-source compliance: binary files, license headers | `pre-commit run oat-check` |
| Build | The PJRT plugin can be compiled | `./build/build.sh install` |
| Samples | Operator and model samples run successfully | See [examples/README.md](examples/README_en.md) |

## 6. Directory Responsibilities

| Directory | Responsibility |
| --- | --- |
| `xla_npu/pjrt/` | PJRT plugin, clients, device description and the GE/AIR path |
| `xla_npu/service/` | Compilation entry, HLO optimization, IR emission, buffer and execution stream allocation |
| `xla_npu/service/transform/` | NPU-specific HLO passes |
| `xla_npu/service/convert_to_afir/` | AFIR/AscIR auto-fusion backend |
| `xla_npu/backend/` | Fused-operator emission and runtime thunks |
| `xla_npu/stream_executor/` | NPU StreamExecutor and AutoFuse kernel loading |
| `xla_npu/dependency/` | CANN API wrappers, header files and external dependencies |
| `examples/` | Operator and model samples |
| `docs/` | User documents, design documents and development conventions |

## 7. Contribution Levels

| Type | Scope | Recommended Process |
| --- | --- | --- |
| General contribution | Bug fixes, document corrections and minor style adjustments | Submit a PR directly and merge it after CI and review pass |
| Feature contribution | New operator support, backend capabilities and performance optimization | Submit an Issue to discuss the solution first and then submit a PR |
| Architecture contribution | Module boundaries, build process and external API adjustments | First form a design document through an Issue or SIG discussion and then submit a PR |

For architecture-related changes, it is recommended that you attach a design description to the PR, covering the change background, solution comparison, impact scope and verification results.

## 8. Testing Requirements

- **Bug fixes**: describe the reproduction method and the verification results after the fix.
- **Operator or fusion changes**: run `examples/ops` and confirm that the results of related operators are consistent with the CPU results.
- **Model-related changes**: run `examples/mmoe` or `examples/qwen` and confirm that the end-to-end results and performance show no obvious regression.
- **Build-related changes**: verify the complete build and sample run for at least one value of `--npu-auto-fuse-backend`.

Thank you for your contribution!
