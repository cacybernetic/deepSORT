"""Prepare a pretrained Re-ID checkpoint for fine-tuning on a new dataset.

------------------------------------------------------------------------
Theoretical background
------------------------------------------------------------------------
A Re-ID network like OSNet can be conceptually split into three parts:

    1. BACKBONE  : the convolutional feature extractor (conv1..conv5).
                   Learns generic person features (silhouette, texture,
                   clothing color) that transfer well across datasets.

    2. PROJECTION: the FC + BNNeck layers. Maps backbone features to a
                   discriminative embedding space. Mildly task-specific.

    3. CLASSIFIER: the final linear layer producing class logits. Its
                   output dimension is the number of identities in the
                   *training* dataset. Strictly task-specific.

Transfer learning rule of thumb:
    - The deeper the layer, the more task-specific.
    - Reuse what's generic, retrain what's specific.

This script keeps the backbone (and optionally PROJECTION), and
ALWAYS rebuilds the classifier — the dimension mismatch makes any
attempt at copying meaningless.

The output is a single .pth file containing the prepared state_dict.
Actual fine-tuning is then done by the standard train.py with:

    model:
      pretrained_weights: <output_path of this script>

------------------------------------------------------------------------
Usage
------------------------------------------------------------------------
    python -m deepsort.reid.entrypoints.finetuning -c configs/finetune.yaml
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
from loguru import logger
from torchinfo import summary as torchinfo_summary

from deepsort.reid.dataset import scan_reid_directory
from deepsort.reid.models import osnet as osnet_module
from deepsort.reid.entrypoints.utils import (
    load_config, log_config, namespace_to_dict, setup_output_dir,
    setup_training_logger,
)


# =============================================================================
# Architecture resolution and num_classes detection
# =============================================================================

def resolve_model_config(state: Dict[str, Any], fallback_cfg) -> Dict[str, Any]:
    """Recover the architecture from the source checkpoint, or fallback.

    Rationale: each checkpoint produced by our train.py embeds the YAML
    config it was trained with. Using that information is more reliable
    than asking the user to manually re-declare the architecture in
    finetune.yaml (they might mismatch and create a silent shape error
    later when copying weights).
    """
    embedded = state.get("config")
    if isinstance(embedded, dict) and isinstance(embedded.get("model"), dict):
        logger.info("Using model architecture from source checkpoint metadata")
        return embedded["model"]
    logger.warning(
        "Source checkpoint has no embedded model config; falling back to "
        "configs/finetune.yaml. Make sure the architecture matches!"
    )
    return namespace_to_dict(fallback_cfg)


def count_target_identities(root: Path, min_samples: int) -> int:
    """Scan a Re-ID directory and return the count of *eligible* identities.

    'Eligible' = at least `min_samples` images. This matters because the
    classifier head must match exactly the number of classes the trainer
    will see — which depends on the same filtering rule that
    `ReIDDataset` applies. Keeping the logic consistent here avoids
    off-by-one bugs at training time.
    """
    raw = scan_reid_directory(root)
    counts: Dict[str, int] = defaultdict(int)
    for _, identity in raw:
        counts[identity] += 1
    eligible = [ident for ident, c in counts.items() if c >= min_samples]
    return len(eligible)


def resolve_num_classes(cfg) -> int:
    """Decide the number of classes for the rebuilt classifier head."""
    override = getattr(cfg, "num_classes_override", None)
    if override is not None:
        # Manual override always wins; useful if the user wants to
        # over-provision the head (e.g., for incremental learning later).
        logger.info(f"num_classes from manual override: {override}")
        return int(override)

    root = getattr(cfg.target_dataset, "root", None)
    if root is None:
        raise ValueError(
            "Either target_dataset.root or num_classes_override must be provided"
        )
    root = Path(root)
    min_samples = int(getattr(cfg.target_dataset, "min_samples_per_id", 2))
    n = count_target_identities(root, min_samples)
    if n < 2:
        raise RuntimeError(
            f"Target dataset has only {n} eligible identities (min_samples_per_id="
            f"{min_samples}). Need at least 2 for PK sampling."
        )
    logger.info(f"num_classes auto-detected from {root}: {n} identities")
    return n


# =============================================================================
# Model building and selective weight transfer
# =============================================================================

def build_model(model_cfg: Dict[str, Any], num_classes: int) -> nn.Module:
    """Instantiate the OSNet variant declared in `model_cfg`."""
    name = model_cfg["name"]
    if not hasattr(osnet_module, name):
        available = [n for n in dir(osnet_module) if n.startswith("osnet_")]
        raise ValueError(f"Unknown model '{name}'. Available: {available}")
    builder = getattr(osnet_module, name)
    return builder(
        num_classes=num_classes,
        feature_dim=model_cfg.get("feature_dim", 512),
        loss=model_cfg.get("loss", "softmax_triplet"),
        use_ibn=model_cfg.get("use_ibn", False),
    )


def transfer_weights(
    target_model: nn.Module,
    source_state_dict: Dict[str, torch.Tensor],
    reset_classifier: bool,
    reset_fc: bool,
    reset_bnneck: bool,
) -> Tuple[int, int, list]:
    """Copy compatible weights from `source_state_dict` into `target_model`.

    Strategy:
        1. Start with a fresh (Kaiming/normal) target model — every layer
           has well-initialized weights by default.
        2. Filter the source state dict to drop:
             - layers explicitly marked for reset
             - layers with shape mismatch (defensive: prevents silent failure)
             - keys not present in the target (unexpected/extra)
        3. Load the filtered dict with strict=False so 'missing' keys
           (= things we intentionally kept fresh) don't raise.

    Why this works: parameters NOT loaded keep their freshly-initialized
    values from `build_model()`. So 'reset' is really 'don't copy' here,
    which is the cleanest formulation.

    Returns:
        (num_copied, num_reset, list_of_reset_layer_names)
    """
    # Step 1: declare which top-level modules to skip
    skip_prefixes = []
    reset_log = []
    if reset_classifier:
        skip_prefixes.append("classifier.")
        reset_log.append("classifier")
    if reset_fc:
        skip_prefixes.append("fc.")
        reset_log.append("fc")
    if reset_bnneck:
        skip_prefixes.append("bnneck.")
        reset_log.append("bnneck")

    # Step 2: build the filtered dict
    target_state = target_model.state_dict()
    filtered: Dict[str, torch.Tensor] = {}
    n_copied = 0
    n_shape_mismatch = 0

    for k, v in source_state_dict.items():
        # Drop layers we want to reset
        if any(k.startswith(p) for p in skip_prefixes):
            continue
        # Drop unexpected keys (architecture mismatch between source and target)
        if k not in target_state:
            continue
        # Drop shape mismatches (e.g., source.fc has different feature_dim)
        if target_state[k].shape != v.shape:
            logger.warning(
                f"Shape mismatch on '{k}': source {tuple(v.shape)}, "
                f"target {tuple(target_state[k].shape)}; left at fresh init"
            )
            n_shape_mismatch += 1
            continue
        filtered[k] = v
        n_copied += 1

    # Step 3: load — strict=False because some keys are deliberately missing
    missing, unexpected = target_model.load_state_dict(filtered, strict=False)
    # 'missing' here are the layers we kept fresh; this is by design.
    # 'unexpected' should be empty since we already filtered to known keys.
    if unexpected:
        logger.warning(f"Unexpected keys (ignored): {unexpected}")

    return n_copied, len(reset_log), reset_log


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a Re-ID checkpoint for fine-tuning on a new dataset"
    )
    parser.add_argument("--config", "-c", required=True, help="Path to finetune.yaml")
    args = parser.parse_args()

    # ----- Config -----
    cfg = load_config(args.config)

    output_path = Path(cfg.output_path)
    setup_output_dir(output_path.parent.parent)        # parent of /checkpoints
    setup_training_logger(output_path.parent.parent, debug=False)

    logger.info("=" * 70)
    logger.info("Re-ID fine-tuning preparation")
    logger.info("=" * 70)
    log_config(cfg)

    device = torch.device(str(cfg.device))

    # ----- Load source checkpoint -----
    source_path = Path(cfg.source_checkpoint)
    if not source_path.is_file():
        logger.error(f"Source checkpoint not found: {source_path}")
        sys.exit(1)

    logger.info(f"Loading source checkpoint: {source_path}")
    state = torch.load(str(source_path), map_location=device, weights_only=False)
    source_sd = state.get("model", state)

    # Strip the DDP prefix if the source was saved under DataParallel
    if any(k.startswith("module.") for k in source_sd):
        source_sd = {k.removeprefix("module."): v for k, v in source_sd.items()}

    src_epoch = state.get("epoch")
    src_metric = state.get("best_metric")
    if src_epoch is not None:
        logger.info(f"Source provenance: epoch={src_epoch}, best_metric={src_metric}")

    # ----- Resolve target architecture and num_classes -----
    model_cfg = resolve_model_config(state, cfg.model)
    target_num_classes = resolve_num_classes(cfg)

    logger.info(
        f"Target architecture: {model_cfg['name']} "
        f"(feature_dim={model_cfg.get('feature_dim')}, "
        f"use_ibn={model_cfg.get('use_ibn', False)}, "
        f"num_classes={target_num_classes})"
    )

    # ----- Build target model (fresh initialization) -----
    # NOTE: build_model uses the standard OSNet init (Kaiming for conv,
    # constant 1/0 for BN, normal(0, 0.01) for Linear). Layers we don't
    # copy from source will keep these fresh values — which is exactly
    # what 'reset' means in this script.
    target_model = build_model(model_cfg, num_classes=target_num_classes).to(device)
    target_model.eval()                # we don't train here; eval is the cleaner default

    # ----- Transfer compatible weights -----
    reset_cfg = cfg.reset
    logger.info(
        f"Layers to reset: classifier={reset_cfg.classifier}, "
        f"fc={reset_cfg.fc}, bnneck={reset_cfg.bnneck}"
    )
    n_copied, n_reset, reset_log = transfer_weights(
        target_model,
        source_sd,
        reset_classifier=reset_cfg.classifier,
        reset_fc=reset_cfg.fc,
        reset_bnneck=reset_cfg.bnneck,
    )
    logger.success(
        f"Copied {n_copied} tensors from source; "
        f"reset {n_reset} layer groups: {reset_log}"
    )

    # ----- Print model summary -----
    h = int(getattr(cfg.model, "height", 256))
    w = int(getattr(cfg.model, "width", 128))
    try:
        info = torchinfo_summary(
            target_model,
            input_size=(1, 3, h, w),
            depth=3,
            col_names=("input_size", "output_size", "num_params"),
            verbose=0,
            device=device,
        )
        logger.info(f"Rebuilt model architecture:\n{info}")
    except Exception as exc:                                # pragma: no cover
        logger.warning(f"torchinfo summary failed ({exc}); falling back to repr")
        logger.info(f"Model:\n{target_model}")

    total_params = sum(p.numel() for p in target_model.parameters())
    logger.info(f"Total parameters: {total_params / 1e6:.3f}M")

    # ----- Save -----
    # We save in a format compatible with our standard load_checkpoint().
    # Required key: 'model'. Optional but useful keys for downstream
    # tooling: 'config', 'source_checkpoint', 'reset_layers',
    # 'target_num_classes'. We do NOT include optimizer/scheduler since
    # the trainer will create fresh ones (fine-tuning starts a new
    # optimization trajectory).
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": target_model.state_dict(),
        "config": {"model": model_cfg},
        "source_checkpoint": str(source_path),
        "source_epoch": src_epoch,
        "source_best_metric": src_metric,
        "reset_layers": reset_log,
        "target_num_classes": target_num_classes,
        "epoch": -1,                      # signals 'not trained yet'
        "best_metric": -float("inf"),
    }

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(output_path)         # atomic write

    size_mb = output_path.stat().st_size / 1e6
    logger.success("=" * 70)
    logger.success(f"Saved prepared weights ({size_mb:.2f} MB):")
    logger.success(f"   {output_path.resolve()}")
    logger.success("=" * 70)
    logger.info(
        f"Next step: in your train.yaml, set\n"
        f"   model:\n"
        f"     pretrained_weights: {output_path}\n"
        f"and run trainrid --config <your_train.yaml>"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("Fine-tuning preparation interrupted by user (Ctrl-C)")
        sys.exit(130)
