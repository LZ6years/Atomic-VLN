# Repository Guidelines

## Project Structure & Module Organization
Core Python package code lives in `prismatic/` (models, training, preprocessing, and VLA datasets). UAV-specific training and serving entrypoints are in `vla-scripts/` (for example, `finetune_uav.py`, `openvla_act.py`). General training/data scripts are in `scripts/`, and robot evaluation utilities are under `experiments/robot/`. Project metadata and tooling are defined in `pyproject.toml`, `.pre-commit-config.yaml`, and `Makefile`.

## Build, Test, and Development Commands
- `pip install -e .` installs the package in editable mode.
- `pip install -e .[dev]` installs developer tools (Black, Ruff, pre-commit, etc.).
- `make check` runs formatting/lint checks without modifying files (`black --check`, `ruff check`).
- `make autoformat` applies Black and Ruff fixes in place.
- `make clean` removes Python cache files.
- `bash vla-scripts/finetune_uav.sh` launches the UAV finetuning workflow.
- `python vla-scripts/openvla_act.py` starts inference/evaluation serving.

## Coding Style & Naming Conventions
Use Python with 4-space indentation and follow Black/Ruff defaults configured in `pyproject.toml`:
- Max line length: `121`
- Ruff lint families: `A,B,E,F,I,RUF,W`
Use `snake_case` for functions/variables/modules, `PascalCase` for classes, and keep script names descriptive (for example, `convert_openvla_weights_to_hf.py`). Run `make autoformat` before opening a PR.

## Testing Guidelines
This repository does not currently include a dedicated `tests/` suite. Minimum validation for changes:
- Run `make check` for static quality gates.
- Run the relevant smoke path for your change (for example, finetuning script, conversion script, or evaluation runner).
For new features, add focused tests where practical (prefer a new `tests/` directory with `test_*.py` naming) and document required GPU/data assumptions in the PR.

## Commit & Pull Request Guidelines
This workspace snapshot does not include `.git` history, so no strict in-repo commit schema could be verified here. Use clear, imperative commit subjects with scope, e.g. `vla: fix UAV dataset normalization`.

PRs should include:
- What changed and why
- Repro steps/commands run (lint, smoke scripts)
- Data/model path assumptions and hardware notes (GPU count, CUDA)
- Linked issue(s) and logs/screenshots when behavior changes

## Security & Configuration Tips
Do not commit local absolute paths, secrets, or large model artifacts/checkpoints. Keep machine-specific values in local script edits or environment variables, and verify `.gitignore` coverage before adding new outputs.