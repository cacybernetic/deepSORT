# Contributing to DeepSORT From Scratch

Thank you for your interest in contributing! 🚀
All contributions are welcome: bug fixes, documentation improvements, new features (additional Re-ID backbones, alternative trackers, new evaluation metrics, etc.), and performance optimizations.

This document guides you through the contribution process.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Before You Start](#before-you-start)
- [Development Environment Setup](#development-environment-setup)
- [Project Architecture](#project-architecture)
- [Contribution Workflow](#contribution-workflow)
- [Code Conventions](#code-conventions)
- [Testing](#testing)
- [Documentation](#documentation)
- [Reporting a Bug](#reporting-a-bug)
- [Suggesting a Feature](#suggesting-a-feature)
- [Questions](#questions)

## Code of Conduct

This project follows a [Code of Conduct](./CODE_OF_CONDUCT.md). By participating, you agree to uphold its terms. Please read it.

## Before You Start

- Check existing [issues](https://github.com/cacybernetic/deepSORT/issues) to see if your bug or suggestion has already been reported.
- For significant changes (new feature, heavy refactoring, alternative architectures), open an issue first to discuss with the maintainers. This avoids working on something that may not be accepted.
- For changes touching the Re-ID training recipe (loss functions, sampler, schedulers, augmentations) or the DeepSORT tracker algorithm itself (Kalman filter, matching strategy, cascade), please cite the relevant paper(s) and explain the expected impact (e.g., on mAP, on ID switch rate) in your issue or PR description.

## Development Environment Setup

The project uses Python 3.10+ and `uv` as the package manager.

1. Fork the repository and clone it locally:

```bash
git clone https://github.com/YOUR_USERNAME/deepSORT.git
cd deepSORT
```

2. Create a virtual environment and install dependencies:

```bash
uv venv --python 3.10
source .venv/bin/activate   # or .venv\Scripts\activate on Windows

make install        # CPU-only PyTorch wheels (training on CPU, or pure inference)
# or
make gpu_install    # CUDA-enabled PyTorch wheels (GPU training)
```

> If you only plan to work on the tracker code (`src/deepsort/tracker/`), the CPU install is enough — the tracker has no PyTorch dependency.

3. Install development tooling (optional but recommended):

```bash
uv pip install pre-commit ruff black mypy pytest
pre-commit install
```

## Project Architecture

Before contributing, please understand the high-level layout of the codebase:

```
src/deepsort/
├── reid/             ← PyTorch: model, training, evaluation, export, fine-tuning
│   ├── models/       ← Re-ID backbones (currently OSNet, 5 variants + IBN)
│   ├── lossfn.py     ← CE label-smooth + triplet batch-hard + ReIDLoss wrapper
│   ├── dataset.py    ← ReIDDataset + PK sampler
│   ├── ...
│   └── entrypoints/  ← CLI entry points: trainrid, evalrid, finetuneprep, exportw
├── tracker/          ← NumPy + SciPy ONLY (no PyTorch): the runtime tracker
│   ├── kalman_filter.py
│   ├── track.py
│   ├── matching.py
│   └── tracker.py
├── detection.py      ← YOLOv8 ONNX detector (onnxruntime)
├── extractor.py      ← Re-ID ONNX feature extractor (onnxruntime)
└── entrypoints/
    └── infer.py      ← runds: end-to-end inference pipeline
```

**Architectural rule (important).** The `src/deepsort/tracker/` module is intentionally free of PyTorch. The runtime tracker must work in environments where only `onnxruntime`, `numpy`, `scipy`, and `opencv` are installed. **Do not introduce PyTorch imports under `tracker/`.** If you need a tensor operation, use NumPy or SciPy.

The same applies to `detection.py` and `extractor.py`: they wrap ONNX models via `onnxruntime` and must stay PyTorch-free.

## Contribution Workflow

1. Create a branch from `main` with an explicit name:

   `git checkout -b feature/my-new-feature`
   or
   `git checkout -b fix/bug-fix-xyz`

2. Make your changes following the [code conventions](#code-conventions) below.

3. Test your changes (see [Testing](#testing)):
   - Ensure training, evaluation, ONNX export, and tracker inference still work.
   - For new features, add a small functional test under `tests/`.

4. Commit your changes with clear, conventional messages (see [Commit Conventions](#commit-conventions)).

5. Push your branch and open a Pull Request targeting the `main` branch of the original repository.

6. In the PR description, explain:
   - What you did and why.
   - Any reference to related issues (e.g., `Closes #12`).
   - The tests you ran and their results.
   - Any change in default behavior or configuration.

7. Maintainers will review your PR, may suggest changes, and merge it once ready.

## Code Conventions

### Python

- Follow [PEP 8](https://peps.python.org/pep-0008/) as much as possible. The project includes `ruff` and `black` configuration; running `pre-commit run --all-files` catches most issues automatically.
- Use **static typing** (type hints) for public function signatures.
- Document classes and functions with concise **docstrings**. When implementing a published method, cite the paper (e.g., `# Bag of Tricks (Luo et al., 2019), §3.2` or in the docstring).
- Use **explicit variable names**: `embedding`, `query_features`, `gallery_pids` — not `x`, `q`, `g`.
- The project uses `torch`, `numpy`, `opencv-python`, `onnxruntime`, `scipy`, `loguru`, `tqdm`. Avoid introducing heavy new dependencies — open an issue first to discuss.

### Architectural conventions

- **PyTorch code stays under `src/deepsort/reid/`.** The tracker (`src/deepsort/tracker/`), detector wrapper (`detection.py`), and extractor wrapper (`extractor.py`) must remain PyTorch-free.
- **Configuration is YAML-only.** No hardcoded paths or hyperparameters in entry points; everything goes through the `--config` argument.
- **Loguru for logging.** All log lines go through `logger.info` / `logger.warning` etc. — not `print`. The loguru handler is routed through `tqdm.write` to play nicely with progress bars.
- **Reproducibility.** Any training-related code path that depends on randomness must call `set_seed` at the start.

### Commit Conventions

Use English, structured commit messages following [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>: <short description>

<optional body>
```

Common types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `chore`.

Example:

```
feat: add cosine annealing scheduler

Adds WarmupCosineLR as an alternative to the default
WarmupMultiStepLR. Configurable via scheduler.type in train.yaml.
Closes #23.
```

## Testing

The project includes smoke tests under `tests/`. For substantial changes, you should also run a manual functional test on a small dataset:

- **Re-ID training**: run 5–10 epochs on a small dataset (a subset of Market-1501 with 20–30 identities is fine) and check that the training curves look reasonable (CE loss decreases, triplet loss decreases or stabilizes, validation mAP increases).
  ```bash
  trainrid --config configs/train.yaml
  ```
- **Evaluation**: run on the validation split and check that the report is generated without errors and that mAP/CMC look consistent with what the training reported.
  ```bash
  evalrid --config configs/eval.yaml
  ```
- **ONNX export**: run and verify the numerical check passes (`max abs diff < 1e-4` in the logs).
  ```bash
  exportw --config configs/export.yaml
  ```
- **Tracker inference**: run on a short sample video and verify that IDs stay stable on visible objects and that the FPS is reasonable.
  ```bash
  runds --config configs/infer.yaml
  ```

Mention which of these you ran in your PR description.

### Adding new tests

When adding a new feature or fixing a non-trivial bug, please include a test:

- For pure-Python logic (sampling, matching, gating, etc.): a small `pytest` test under `tests/`.
- For training-related changes: a quick smoke test (one or two iterations on synthetic data) as a `if __name__ == "__main__":` block in the module.

## Documentation

- **README** ([README.md](./README.md)): keep up to date if you change CLI behavior, add a new command, or add/rename configuration keys.
- **Academic documentation** ([docs/CONCEPTS.en.md](./docs/CONCEPTS.en.md) and [docs/CONCEPTS.fr.md](./docs/CONCEPTS.fr.md)): for additions to the theoretical content (new loss function, new sampling strategy, new tracker variant), document the concept in **both** languages. If you are not comfortable in French, write the English version only and a maintainer will translate.
- **Code comments**: when implementing a method from a paper, include a comment referencing the paper, e.g.:
  ```python
  # BNNeck: BatchNorm between the embedding and the classifier head.
  # See Luo et al., "Bag of Tricks and A Strong Baseline" (CVPR Workshops 2019), §3.4.
  ```
- **Configuration keys**: any new key in a `.yaml` file must be:
  1. Set to a sensible default in the corresponding YAML in `configs/`.
  2. Listed in the README's *Configuration files* table if it's a major option.
  3. Documented inline in the YAML with a comment explaining its purpose.

## Reporting a Bug

Open an issue describing:

- **Project version** (or commit hash).
- **Environment**: OS, Python version, PyTorch version, CUDA version (if relevant), GPU model.
- **Steps to reproduce** the bug.
- **Expected behavior** vs **observed behavior**.
- Any **error messages, tracebacks, or relevant logs**.

When reporting a bug related to:

- **Training** (`trainrid`): include the training config YAML, a description of the dataset structure (number of identities, average images per identity), the full traceback, and the training log up to the error.
- **Evaluation** (`evalrid`): include the eval config, the checkpoint name, and the report files (or relevant excerpts).
- **ONNX export** (`exportw`): include the export config and the verification output (max abs diff, missing/unexpected keys).
- **Tracker inference** (`runds`): include the inference config, a description of the scene (single person / crowded / fast motion), and ideally a short video clip or screenshot showing the bug. For ID switches or lost tracks, indicate the approximate frame numbers where the issue occurs.

## Suggesting a Feature

Suggestions are welcome! Open an issue with the `enhancement` tag, explaining:

- The **problem** your feature solves.
- A **description of the proposed solution**.
- For research-grade features (new loss, new sampler, new tracker variant), include a **reference** to the paper or technique you'd be implementing.
- Any **usage example** or API sketch.

## Questions

If you have a question about the code or its usage, you can:

- Open an issue with the `question` tag — preferred, so others benefit from the answer.
- Contact the maintainers directly:
  - **Author**: DOCTOR MOKIRA – dr.mokira@gmail.com
  - **Maintainer**: CONSOLE ART CYBERNETIC – ca.cybernetic@gmail.com

For conceptual questions ("why is BNNeck necessary?", "what does cascade matching solve?"), see the [academic documentation](./docs/CONCEPTS.en.md) first — there's a good chance the answer is already there with the relevant references.

---

Thank you for contributing to **DeepSORT From Scratch**! ❤️
