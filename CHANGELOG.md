# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

#### Re-ID model architecture (`src/deepsort/reid/models/osnet.py`)
- OSNet (Omni-Scale Network, Zhou et al., 2019) implementation with five width-scaled variants: `osnet_x1_0`, `osnet_x0_75`, `osnet_x0_5`, `osnet_x0_25`, and `osnet_ibn_x1_0`.
- OSBlock with four parallel branches of increasing receptive field (3×3, 5×5, 7×7, 9×9) using depth-wise convolutions to keep parameter count low.
- Channel-attention Aggregation Gate (AG) per branch, following the squeeze-and-excitation pattern.
- BNNeck head: BatchNorm layer inserted between the embedding FC and the classifier, with non-trainable bias (β = 0), decoupling triplet and cross-entropy training geometries (Luo et al., 2019).
- Instance-Batch Normalization option (`use_ibn=True`) in `osnet_ibn_x1_0` for improved cross-domain generalization.
- Configurable embedding dimension (`feature_dim`) and number of training classes (`num_classes`).

#### Dataset loading and sampling (`src/deepsort/reid/dataset.py`)
- `ReIDDataset`: folder-based dataset supporting one sub-directory per identity (`id_xxxx/*.jpg`), with deterministic alphabetical label assignment for checkpoint compatibility across runs.
- Support for `identities_subset` to restrict a dataset to a known list of identity names (used by the train/val split helpers).
- Support for an externally provided `id_to_label_map` to enforce a unified label mapping across separate query and gallery datasets, preventing silent CMC/mAP corruption on cross-dataset evaluation.
- `return_path` mode in `__getitem__` for debugging and retrieval visualization.
- `RandomIdentitySampler`: PK identity sampler (P identities × K samples per batch, Hermans et al., 2017), required for online batch-hard triplet mining. Identities with fewer than K images are filled with replacement.
- Per-epoch deterministic shuffling via `sampler.set_epoch(epoch)`.

#### Dataset validation and caching (`src/deepsort/reid/data_scan.py`)
- `scan_reid_dataset`: validated dataset scanner that filters files before they can crash a training run. Checks applied in order of cost: extension whitelist, PIL format recognition, header parsability, dimension bounds (`min_size`, `max_size`), and optional full pixel decode (`paranoid=True`).
- Detection and reporting of all known corruption modes: unsupported extension, text file renamed with an image extension, truncated or partially written file, image with bogus dimensions, and file placed directly at the dataset root (outside any identity folder).
- Fingerprint-based cache (SHA1 over sorted `(relpath, file_size)` pairs) stored under `<root>/.reid_cache/scan_*.json`. The cache is invalidated automatically when any file is added, removed, or replaced, and is unaffected by copy/move operations that preserve sizes.
- Atomic cache writes (write to `.tmp`, then rename) to prevent cache corruption on interrupted runs.
- Parallel validation via `ThreadPoolExecutor` for fast scanning of large datasets.
- `filter_identities_by_min_samples`: post-scan filter that drops identities below a minimum sample threshold and records them in the `skipped` list for inspection.
- `ScanReport` dataclass carrying `valid`, `invalid`, and `skipped` lists with per-file diagnostic messages, plus aggregate statistics (num identities, avg/min/max samples per identity).
- `scan_reid_directory` backward-compatible wrapper that returns the `List[Tuple[str, str]]` shape consumed by the rest of the codebase, while internally using the validated scanner and cache.
- Integration of the scanner into `ReIDDataset.__init__`: every dataset construction triggers a scan (or cache lookup). The scan report is exposed as `dataset.scan_report` for programmatic inspection.
- Integration of the scanner into `make_train_val_split` and `build_query_gallery_from_paths`: the identity enumeration step and the subsequent `ReIDDataset` construction share the same cache, so each function triggers at most one scan per root directory.

#### Training augmentations (`src/deepsort/reid/augmentations.py`)
- `build_train_transforms`: Bag-of-Tricks augmentation pipeline (Luo et al., 2019). Operation order: Resize → HFlip → Pad+Crop → ColorJitter → ToTensor → Normalize → RandomErasing.
- Random Erasing (Zhong et al., 2017) applied after normalization on tensors. Configurable probability, area scale range, and aspect ratio range.
- Deliberate exclusion of rotations and vertical flips to preserve orientation and color cues.
- `build_eval_transforms`: deterministic pipeline (Resize → ToTensor → Normalize) for validation and inference.
- ImageNet mean/std normalization for compatibility with pretrained backbones.

#### Loss functions (`src/deepsort/reid/lossfn.py`)
- `CrossEntropyLabelSmooth`: cross-entropy with label smoothing (Szegedy et al., 2016), preventing overconfidence and acting as a strong regularizer.
- `TripletLoss` with online batch-hard mining (Hermans et al., 2017): for each anchor in the batch, select the hardest positive (maximum intra-class distance) and the hardest negative (minimum inter-class distance). Supports Euclidean and cosine distances, fixed margin, and soft margin.
- `ReIDLoss` wrapper combining both losses with configurable per-term weights (`ce_weight`, `triplet_weight`). Returns the total loss and a log dict compatible with `MetricTracker`.
- Reporting of `active_triplets` fraction (triplets with non-zero loss) as a training health indicator.

#### Optimizer and scheduler (`src/deepsort/reid/optimizers.py`, `src/deepsort/reid/schedulers.py`)
- `build_param_groups`: constructs separate optimizer parameter groups for (a) weights with weight decay and (b) BatchNorm parameters and all biases without weight decay, following Goyal et al. (2017).
- Layer-wise learning rate multipliers via `layer_lr_multipliers` (glob pattern → float dict): the first matching pattern wins, enabling discriminative learning rates per layer group.
- Layer freezing via `frozen_patterns` (glob patterns for `requires_grad = False`) and `freeze_feature_layers` convenience flag.
- `WarmupMultiStepLR`: linear warmup for `warmup_epochs` epochs from `lr × warmup_start_factor` up to base LR, followed by step decay at configurable `milestones`.
- `WarmupCosineLR`: same warmup phase followed by cosine annealing to `eta_min`.

#### Evaluation metrics (`src/deepsort/reid/metrics.py`)
- `extract_features`: GPU-accelerated feature extraction over a DataLoader, with optional test-time augmentation (horizontal flip + average of the two embeddings).
- CMC (Cumulative Matching Characteristics) curve computation at multiple ranks.
- mAP (mean Average Precision) under the Market-1501 protocol (Zheng et al., ICCV 2015): per-query AP integrates precision over all correct gallery matches.
- `compute_distance_matrix`: pairwise distance matrix between query and gallery feature sets (cosine or Euclidean).

#### Training loop (`src/deepsort/reid/entrypoints/train.py`, `configs/train.yaml`)
- Complete training loop with gradient accumulation (`accum_steps`), mathematically equivalent to training on a proportionally larger batch.
- Pending-gradient flush at epoch end to prevent gradient bleed across epoch boundaries when `len(loader) % accum_steps != 0`.
- Per-epoch validation (CMC + mAP) with configurable frequency (`eval_freq`).
- Loguru logging routed through `tqdm.write` so log lines never overwrite active progress bars.
- Training curve plot regenerated at every epoch (`training_curves.png`): total loss, per-component loss, active triplet fraction, validation mAP, Rank-K accuracy.
- `history.json` written at every epoch alongside the checkpoint, enabling analysis without loading PyTorch.
- Two validation source modes: single root with `val_ratio` identity split (Mode 1), or separate `test_root` with `val_ratio` fraction of its identities subsampled for fast in-training validation (Mode 2).

#### Checkpoint management (`src/deepsort/reid/utils.py`)
- `save_checkpoint`: epoch-named checkpoint with automatic rotation. At most `max_checkpoints` files are kept; excess files are deleted after each write. Atomic write (`.tmp` then rename).
- `save_best_model`: writes `best.pth` alongside epoch checkpoints. Never touched by rotation.
- `load_checkpoint`: restores model, optimizer, and scheduler state. Strips `module.` DDP prefix automatically. When `strict=True`, pre-checks all tensor shapes before calling `load_state_dict` and raises a descriptive `RuntimeError` listing each mismatching layer and the three recovery options (revert config / start fresh / use finetuning).
- `find_latest_checkpoint`: scans a checkpoint directory for `epoch_*.pth` files (regex match, ignores `best.pth` and other files) and returns the most recent one.
- Priority-based resume logic: `find_latest_checkpoint` → `pretrained_weights` → fresh start.

#### Dataset splitting helpers (`src/deepsort/reid/utils.py`)
- `make_train_val_split`: splits a Re-ID directory into `(train_dataset, query_subset, gallery_subset)`. Identities are strictly disjoint between train and val (proper Re-ID protocol). Supports Mode 1 (single root) and Mode 2 (separate `test_root`). Accepts scan-related kwargs forwarded to the validated scanner.
- `split_query_gallery`: for each identity in a val dataset, assigns `num_query_per_id` images to query and the rest to gallery. Returns `torch.utils.data.Subset` instances.
- `build_query_gallery_from_paths`: builds query and gallery from two separate directories (Market-1501 / DukeMTMC-reID protocol) with a unified `id_to_label` map computed from the union of both directories' identity names. Returns `Subset` instances for downstream uniformity with the auto-split path.

#### Full evaluation report (`src/deepsort/reid/entrypoints/evaluate.py`, `configs/eval.yaml`)
- Timestamped output subfolder per evaluation run for full reproducibility.
- Snapshot of the config file used into the output folder.
- Detailed metric computation: CMC curve, mAP, per-query AP, per-identity mean AP, first-correct-rank per query.
- Distance distribution analysis: positive (same-identity) and negative (different-identity) pair distances, and their gap as a feature-space separability diagnostic.
- CSV exports: `summary_metrics.csv`, `per_query_ap.csv`, `per_identity_ap.csv`, `cmc_curve.csv`, `top_k_retrievals.csv`.
- Plots: CMC curve, per-query AP histogram with mean/median lines, positive/negative distance distributions, per-identity AP bar chart (sorted by difficulty), 2D PCA projection of embeddings colored by identity.
- Retrieval examples grid: mix of easy and hard queries, gallery top-K displayed with green/red borders for correct/incorrect matches.
- `summary.txt` human-readable report with metric interpretations and adaptive recommendations based on the actual values.
- `metrics_explanation.md` embedding academic definitions of every reported metric.
- Two evaluation modes: auto-split (single `root`) and explicit (`query_root` + `gallery_root`). Mode dispatch is automatic; only one of the two modes needs to be configured.

#### Fine-tuning workflow (`src/deepsort/reid/entrypoints/finetuning.py`, `configs/finetune.yaml`)
- `finetuneprep` entry point: loads a source checkpoint, rebuilds OSNet with the new dataset's `num_classes`, copies all compatible weights (backbone always kept; FC, BNNeck, and classifier layers configurable), and saves a training-ready `.pth`.
- Layer-wise learning rate multipliers and partial freezing configurable in `train.yaml` for the fine-tuning run.

#### ONNX export (`src/deepsort/reid/entrypoints/export.py`, `configs/export.yaml`)
- L2 normalization embedded in the exported ONNX graph (no extra step at inference).
- Dynamic batch axis support (`dynamic_batch: true`) for variable-size inference.
- Graph simplification via `onnxsim`.
- Model metadata embedded in the ONNX file: `model_name`, `input_size`, `feature_dim`.
- Numerical verification against the PyTorch model post-export (max absolute difference logged; configurable via `verify: true/false`).

#### DeepSORT tracker (`src/deepsort/tracker/`)
- `KalmanFilter`: 8-state linear filter (`[cx, cy, a, h, ẋ, ẏ, ȧ, ḣ]`), constant-velocity motion model. Size-aware process noise: diagonal scales with bounding-box height so motion uncertainty is consistent across near and far objects. Cholesky-based update step for numerical stability.
- `KalmanFilter.gating_distance`: Mahalanobis distance between predicted measurement and candidate, thresholded at the 95th percentile of χ²(4) = 9.4877 to reject physically implausible associations.
- `Track`: three-state lifecycle machine (Tentative → Confirmed → Deleted). Tentative tracks require `n_init` consecutive matches; Confirmed tracks survive up to `max_age` missed frames.
- Per-track appearance gallery: stores the last `nn_budget` L2-normalized feature vectors. Distance to a new detection is the minimum cosine distance over all gallery entries, robust to single bad extractions.
- `NearestNeighborDistanceMetric`: cosine nearest-neighbor gallery metric shared across all confirmed tracks.
- `min_cost_matching`: bipartite assignment via `scipy.optimize.linear_sum_assignment`. Entries above `max_distance` are set to `max_distance + ε` before Hungarian and filtered out afterwards (no forced bad matches).
- `gate_cost_matrix`: sets infeasible (track, detection) pairs to infinity using the Mahalanobis gating distances before the assignment step.
- `matching_cascade`: level-by-level matching on `time_since_update` (fresher tracks matched first) with appearance + gating cost, followed by an IoU-only fallback for tentative tracks and unmatched confirmed tracks.
- `Tracker`: top-level orchestrator exposing `predict()` and `update(detections)` per frame.

#### Inference pipeline (`src/deepsort/detection.py`, `src/deepsort/extractor.py`, `src/deepsort/entrypoints/infer.py`, `configs/infer.yaml`)
- `YOLOv8Detector`: YOLOv8 ONNX inference via `onnxruntime`. Letterbox resize to 640×640 (aspect-ratio preserving, gray padding), BGR→RGB, scale to [0, 1], NCHW. Output post-processing: transpose, confidence + class filtering, center-form to xyxy, letterbox inverse, NMS via `cv2.dnn.NMSBoxes`. No PyTorch dependency.
- `FeatureExtractor`: OSNet ONNX inference via `onnxruntime`. Resize to 256×128, BGR→RGB, ImageNet normalize, NCHW. L2 normalization is baked into the ONNX graph. No PyTorch dependency.
- `runds` entry point: webcam and video file sources, FPS overlay, live OpenCV display, optional video recording. The full tracker pipeline — YOLOv8 detection, OSNet feature extraction, Kalman prediction, cascade matching — runs with zero PyTorch dependency at inference time.

#### Project infrastructure and utilities (`src/deepsort/reid/utils.py`, `src/deepsort/reid/entrypoints/utils.py`)
- `set_seed`: seeds Python `random`, NumPy, and PyTorch (CPU + all CUDA devices). Optional `deterministic=True` mode forces cuDNN deterministic algorithms and disables autotuning for bit-exact reproducibility.
- `AverageMeter`: running weighted average with per-sample count weighting.
- `MetricTracker`: multi-metric tracker accepting the log dict returned by `ReIDLoss.forward()` directly for clean training loop integration.
- `count_parameters`, `format_time` utilities.
- `load_config`: YAML → nested `SimpleNamespace` (attribute-style access, no heavy config framework dependency).
- `validate_config`: sanity-checks required keys and value constraints before training starts (e.g. `batch_size % num_instances == 0`, milestone > warmup, `val_ratio ∈ (0, 1)`).
- `setup_output_dir`: creates the standard `checkpoints/`, `plots/`, `logs/` subfolder layout.
- `setup_training_logger`: configures Loguru with a custom console sink routed via `tqdm.write` (progress bars never overwritten), plus a rotating file handler under `logs/`.
- `namespace_to_dict`: deep conversion of `SimpleNamespace` back to plain dict for JSON serialization (history, config snapshots).

#### Dataset organization script (`scripts/reorganize_reid_dataset.py`)
- Converts Market-1501 / DukeMTMC-reID flat layout (`<pid>_c<cam>_f<frame>.jpg` in a single directory) into the expected `id_xxxx/*.jpg` structure. Supports `--mode link` (symbolic links, zero extra disk space) and `--mode copy`.

#### CLI audit tool (`src/deepsort/reid/entrypoints/scan.py`)
- `scanrid` entry point: audits a dataset before training. Accepts `--root` directly or reads the path from a YAML config via `--config`. Flags: `--paranoid` (full pixel decode), `--force-rescan`, `--no-cache`, `--min-samples` (drop small identities), `--fail-on-invalid` (exit code 2 for CI/CD pipelines), `--quiet`. Prints a human-readable summary table and the list of invalid/skipped files.

#### Project documentation
- `README.md`: detailed repository documentation with badges, table of contents, description, feature list, project structure tree, installation instructions (Linux + Windows, CPU and GPU), dataset format, complete usage guide for all six CLI entry points, configuration reference, documentation links, contribution guide, acknowledgments, and full bibliography with arXiv links.
- `docs/CONCEPTS.en.md`: academic documentation (English, ~680 lines) covering the MOT and Re-ID problem formulation, DeepSORT framework, OSNet architecture with mathematical notation (OSBlock equation, AG formula), every Bag-of-Tricks component (BNNeck, label smoothing, batch-hard triplet, PK sampling, Random Erasing, warmup, no-decay), evaluation protocol (CMC, mAP, distance distributions, cross-camera vs cross-dataset), fine-tuning theory (transfer learning, discriminative LR, layer freezing), DeepSORT tracker algorithm (Kalman 8-state equations, Mahalanobis gating, feature gallery, Hungarian, cascade matching, track lifecycle), and practical considerations.
- `docs/CONCEPTS.fr.md`: full French translation of the academic documentation, preserving mathematical notation and academic register.
- `CONTRIBUTING.md`: contribution guide covering code of conduct, development setup, project architecture rules (no PyTorch under `tracker/`), contribution workflow, code conventions (PEP 8, type hints, paper citation in comments), testing checklist, documentation policy, bug reporting templates per entry point, and feature suggestion guidelines.
- `CODE_OF_CONDUCT.md`: community code of conduct adapted from Contributor Covenant v2.1, with additions specific to an academic project (attribution of published methods, prohibition of code plagiarism).

#### ImageNet-pretrained OSNet backbones (`src/deepsort/reid/models/osnet.py`)
- `pretrained` / `pretrained_cache` arguments on every OSNet factory (`osnet_x1_0`, `osnet_x0_75`, `osnet_x0_5`, `osnet_x0_25`, `osnet_ibn_x1_0`): load the official torchreid ImageNet weights as a starting point. A single model file supports BOTH from-scratch and pretrained training, selected by config — no separate architecture.
- `load_imagenet_pretrained(model, key, ...)`: auto-downloads the official weights (Google Drive, via `gdown`) into `~/.cache/torch/checkpoints` and copies only the tensors whose name AND shape match the model. For `osnet_x0_25` this loads 559/571 tensors (the full backbone); the BNNeck and the Re-ID classifier are correctly left freshly initialized. Works for any `feature_dim` / `num_classes`.
- `PRETRAINED_IMAGENET_IDS`: registry of the five official OSNet ImageNet checkpoints.
- Config flag `model.pretrained_imagenet: true|false` (+ `model.pretrained_cache`) wired through `entrypoints/train.py:build_model`.
- New dependency `gdown` (added via `uv`) for the one-time weight download.

#### Camera-aware evaluation (Market-1501 cross-camera protocol)
- `parse_camid()` and `ReIDDataset.camids`: the camera id is parsed from each filename (`_c<digits>_`) and exposed per sample. New `return_camid` flag makes `__getitem__` return `(img, label, camid[, path])`.
- `extract_features` now returns `(features, pids, camids)`; camera ids flow through validation and evaluation.
- Cross-camera junk filter (same-identity + same-camera gallery items removed per query) applied in both the in-training validation (`entrypoints/train.py`) and the full report (`entrypoints/evaluate.py:compute_detailed_metrics`). Activated automatically when real camera ids are present; skipped (with a warning) otherwise — so metrics are no longer optimistically inflated by trivial same-camera near-duplicates.
- `utils.make_train_val_split` and `build_query_gallery_from_paths` build their query/gallery datasets with `return_camid=True`.

#### Merged multi-source dataset reorganization (`scripts/reorganize_merged_reid.py`)
- Unifies camera labelling across a dataset merged from several Re-ID sources. Recognizes four filename conventions and recovers the camera id from each: DukeMTMC (`_c<cam>_`), MSMT-like (3rd `_`-field), Market-1501 (`c<cam>s<seq>` token), and a quad layout (first three `_`-fields).
- Writes a non-destructive reorganized copy (symlinks by default; `--mode link|copy|move`) where every image is renamed to the canonical `{pid}_c{camid}_{seq}.{ext}` so a single regex recovers the camera everywhere. Emits `camera_map.json` (token → int) and `manifest.csv` (full provenance). `--market-mode full|cam` controls whether Market sequences collapse onto the physical camera. `--dry-run` for analysis only.

#### CPU / low-resource training controls
- `training.num_threads`: caps `torch.set_num_threads` (physical-core count is fastest on CPU; hyper-threading hurts compute-bound convs).
- `data.max_samples_per_id_train`: caps the number of frames kept per identity (evenly spaced across cameras), cutting redundant frames and steps/epoch on slow machines. Threaded through `ReIDDataset` → `make_train_val_split` → `entrypoints/train.py`.

#### Optional learning-rate scheduler
- The `scheduler:` block is now optional: comment it out (or set `name: null`) to train with a constant learning rate. `build_scheduler_from_cfg` returns `None`, and the training loop, checkpointing, resume, and config validation all handle the no-scheduler case.

#### Training-loop UX
- Periodic step log now reports epoch progress (`%`) and per-epoch ETA alongside the running losses, so headless / non-TTY runs (where the live tqdm bar is disabled) still show progress.
- `scripts/sanity_train.py`: fast, fully config-driven end-to-end sanity run on a small identity subset (scan → PK sampler → triplet mining → camera-aware validation → metrics), with health checks (triplet activity, camera-filter effect). Logs via `loguru`.

---

### Changed

- **`scan_reid_directory`** replaced its original naive `os.walk` implementation with a validated scanner backed by a fingerprint cache. The function signature is extended with optional scan parameters; the default return type (`List[Tuple[str, str]]`) is unchanged for backward compatibility.
- **`make_train_val_split`** extended with `test_root` (Mode 2 support) and scan-related kwargs. Existing call sites continue to work without modification.
- **`ReIDDataset.__init__`** extended with `id_to_label_map` (external mapping for cross-dataset eval) and scan-related kwargs.
- **`extract_features`** now returns a 3-tuple `(features, pids, camids)` instead of `(features, pids)`; all call sites (`entrypoints/train.py`, `entrypoints/evaluate.py`) updated.
- **`ReIDDataset.__init__`** further extended with `return_camid` and `max_samples_per_id` (per-identity frame cap).
- **`make_train_val_split`** extended with `max_samples_per_id_train` (applied to the train set only).
- **`load_checkpoint`** tolerates a `None` scheduler/optimizer state (checkpoints produced by a constant-LR run resume cleanly even into a scheduled run, and vice-versa).

---

### Fixed

- **Batch size / num instances mismatch**: `RandomIdentitySampler` now raises a clear `ValueError` at construction time when `batch_size` is not divisible by `num_instances`, instead of producing silently malformed batches that break batch-hard triplet mining.
- **DukeMTMC-reID flat layout**: the original dataset distributes all images in a flat directory (`<pid>_c<cam>_f<frame>.jpg`). The codebase expects `id_xxxx/*.jpg`. Added `scripts/reorganize_reid_dataset.py` to convert the layout, and documented the step in the README under *Dataset format*.
- **OSNet factory `feature_dim` collision**: factory functions (`osnet_x1_0`, etc.) accepted `**kwargs` which were forwarded to `OSNet.__init__`. When both the factory default and the caller supplied `feature_dim`, Python raised `TypeError: got multiple values`. Fixed using `kwargs.setdefault('feature_dim', default_value)` so the caller value always wins.
- **Checkpoint shape mismatch on resume**: switching from Mode 1 (single root, 80% of identities for train) to Mode 2 (separate `test_root`, all training identities used) changes `num_classes` and therefore the classifier weight shape. Resuming from an old checkpoint raised a cryptic PyTorch `RuntimeError`. `load_checkpoint` now pre-checks all tensor shapes in strict mode, intercepts the mismatch, and raises a descriptive error listing each mismatching layer with checkpoint and model shapes, the root cause (dataset config drift), and three recovery options: revert config / start fresh / use `finetuneprep`.
- **Inflated validation/evaluation metrics**: CMC/mAP were computed without the Market-1501 cross-camera junk filter (camera ids were never parsed), so trivial same-camera near-duplicate matches inflated Rank-1/mAP. Now that camera ids flow through the pipeline, the filter is applied and the reported metrics reflect true cross-camera re-identification.
- **Dead triplet loss from an undersized PK batch**: with `batch_size=8` / `num_instances=2` (P=4, K=2) the batch-hard triplet had almost nothing to mine (≈7% active triplets) and the embedding was shaped by cross-entropy alone, capping real mAP. Gradient accumulation did NOT help (triplet and BatchNorm are computed per real mini-batch). Resolved by using a proper PK batch (e.g. 64 = P16×K4) and documenting that `accum_steps` cannot substitute for batch size in metric learning.
- **`best_metric` recorded one epoch late in checkpoints**: the rotating checkpoint was written before the best-model update, so an epoch that set a new best stored the previous `best_metric`. The best-model block now runs first, so checkpoints always carry the up-to-date best precision (correct resume behavior).

---

### Deprecated
<!-- No deprecations in this release. -->

### Security
<!-- No security changes in this release. -->
