# Documentation Overview

English | [简体中文](./README.md)

This directory contains the user guides, design documents and development conventions for XLA-NPU. For a project overview, see the root [README_en.md](../README_en.md).

## Directory Layout

```text
docs/
├── README.md                        # Documentation overview (Chinese)
├── README_en.md                     # Documentation overview (English)
└── zh/
    ├── README.md                    # Feature/support list, constraints and FAQ
    ├── build.md                     # Build and verification guide
    ├── precommit_guide.md           # pre-commit and open-source compliance checks
    ├── overview.png                 # Architecture figure
    └── design/
        └── architecture.md          # Architecture design
```

## User Documentation

- [Features and support list](./en/README.md): overall constraints, supported JAX APIs and FAQ.
- [Build and verification](./en/build.md): dependency preparation, one-click build, runtime environment variables and sample validation.
- [Install and uninstall guide](../INSTALL_GUIDE_en.md): full installation/uninstallation flow and troubleshooting.
- [Sample run verification](../examples/README_en.md): how to run the `ops`, `mmoe` and `qwen` samples and compare results.

## Design Documentation

- [Architecture](./en/design/architecture.md): core components, compilation/execution flow, backend selection and extension mechanisms.
- [Architecture figure](./en/figures/overview.svg): relationship between XLA-NPU, JAX, XLA and CANN.

## Development Conventions

- [Contributing guide](../CONTRIBUTING_en.md): issue/pull request flow, code style, testing and documentation requirements.
- [Commit conventions](./en/precommit_guide.md): clang-format, pre-commit and OAT compliance checks.
- [AI Agent support](../.opencode/README.md): in-repository context and assisted development workflow for OpenCode / Claude Code.

## Related Information

- [Security statement](../SECURITY_en.md): vulnerability reporting channels and process.
- [License](../LICENSE): Apache License 2.0.
- [Open-source compliance configuration](../OAT.xml): open-source compliance check configuration.
