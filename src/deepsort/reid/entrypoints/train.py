"""End-to-end Re-ID training entrypoint.

Reads a YAML config, builds the model / optimizer / scheduler / loss /
dataloaders, runs the training loop with gradient accumulation, periodic
validation, automatic checkpointing with rotation, best-model tracking,
and training-curve plotting.

Usage::

    trainrid --config configs/train.yaml

Or (when developing) ::

    python -m deepsort.reid.entrypoints.train --config configs/train.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend, no display required
import matplotlib.pyplot as plt
import torch
from loguru import logger
from torch.utils.data import DataLoader
from torchinfo import summary as torchinfo_summary
from tqdm import tqdm

from deepsort.reid.augmentations import build_eval_transforms, build_train_transforms
from deepsort.reid.dataset import RandomIdentitySampler
from deepsort.reid.entrypoints.utils import (
    load_config,
    log_config,
    namespace_to_dict,
    setup_output_dir,
    setup_training_logger,
    validate_config,
)
from deepsort.reid.lossfn import ReIDLoss
from deepsort.reid.metrics import evaluate_features, extract_features
from deepsort.reid.models import osnet as osnet_module
from deepsort.reid.optimizers import build_optimizer
from deepsort.reid.schedulers import build_scheduler
from deepsort.reid.utils import (
    MetricTracker,
    count_parameters,
    find_latest_checkpoint,
    format_time,
    get_device,
    load_checkpoint,
    make_train_val_split,
    save_best_model,
    save_checkpoint,
    set_seed,
)

# =============================================================================
# Builders
# =============================================================================


def build_model(cfg, num_classes: int) -> torch.nn.Module:
    """Instantiate the OSNet variant declared in the config."""
    name = cfg.model.name
    if not hasattr(osnet_module, name):
        available = [n for n in dir(osnet_module) if n.startswith("osnet_")]
        raise ValueError(f"Unknown model '{name}'. Available: {available}")
    builder = getattr(osnet_module, name)
    # ImageNet pretrained init is skipped automatically when resuming from a
    # checkpoint or loading explicit pretrained_weights (those overwrite the
    # backbone anyway); see maybe_resume(). Here we only honor the config flag.
    pretrained_imagenet = getattr(cfg.model, "pretrained_imagenet", False)
    return builder(
        num_classes=num_classes,
        feature_dim=getattr(cfg.model, "feature_dim", 512),
        loss=getattr(cfg.model, "loss", "softmax_triplet"),
        use_ibn=getattr(cfg.model, "use_ibn", False),
        pretrained=pretrained_imagenet,
        pretrained_cache=getattr(cfg.model, "pretrained_cache", None),
    )


def build_dataloaders(cfg) -> Tuple[DataLoader, DataLoader, DataLoader, Any, Any]:
    """Build train + query + gallery dataloaders with PK sampling."""
    train_tf = build_train_transforms(height=cfg.data.height, width=cfg.data.width)
    eval_tf = build_eval_transforms(height=cfg.data.height, width=cfg.data.width)

    # Detect validation mode for clear logging. The semantics of
    # cfg.data.val_ratio differs between modes (see make_train_val_split docs).
    test_root = getattr(cfg.data, "test_root", None)
    if test_root:
        logger.info(
            f"Validation source: SEPARATE test_root = '{test_root}' "
            f"(using {cfg.data.val_ratio:.0%} of its identities for in-training validation)"
        )
        logger.info(
            "The remaining test identities are untouched and available "
            "for full final evaluation via `evalrid`."
        )
    else:
        logger.info(
            f"Validation source: SAME root as training "
            f"(val_ratio={cfg.data.val_ratio:.0%} held out)"
        )

    scan_cfg = getattr(cfg.data, "scan", None)
    scan_kwargs = {}
    if scan_cfg is not None:
        scan_kwargs = dict(
            cache_dir=getattr(scan_cfg, "cache_dir", None),
            paranoid_scan=getattr(scan_cfg, "paranoid", False),
            scan_workers=getattr(scan_cfg, "workers", 8),
            force_rescan=getattr(scan_cfg, "force_rescan", False),
            use_scan_cache=getattr(scan_cfg, "use_cache", True),
        )
    train_set, query_subset, gallery_subset = make_train_val_split(
        root=cfg.data.root,
        val_ratio=cfg.data.val_ratio,
        num_query_per_id=cfg.data.num_query_per_id,
        transform_train=train_tf,
        transform_eval=eval_tf,
        min_samples_per_id_train=getattr(cfg.data, "min_samples_per_id_train", 2),
        min_samples_per_id_val=getattr(cfg.data, "min_samples_per_id_val", None),
        max_samples_per_id_train=getattr(cfg.data, "max_samples_per_id_train", None),
        seed=cfg.seed,
        test_root=test_root,
        **scan_kwargs,
    )

    sampler = RandomIdentitySampler(
        labels=train_set.labels,
        batch_size=cfg.training.batch_size,
        num_instances=cfg.training.num_instances,
        seed=cfg.seed,
    )

    pin = getattr(cfg.data, "pin_memory", True)
    nw = cfg.data.num_workers
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.training.batch_size,
        sampler=sampler,
        num_workers=nw,
        pin_memory=pin,
        drop_last=True,
        persistent_workers=nw > 0,
    )
    query_loader = DataLoader(
        query_subset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=nw > 0,
    )
    gallery_loader = DataLoader(
        gallery_subset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=nw > 0,
    )
    return train_loader, query_loader, gallery_loader, train_set, sampler


def build_scheduler_from_cfg(optimizer, cfg):
    """Dispatch to the right scheduler constructor based on config.

    Returns ``None`` when no scheduler is configured — i.e. the whole
    ``scheduler:`` block is commented out / absent, or ``scheduler.name`` is
    null/none. In that case the learning rate stays constant at ``optimizer.lr``.
    """
    sched_cfg = getattr(cfg, "scheduler", None)
    name = getattr(sched_cfg, "name", None) if sched_cfg is not None else None
    if name is None or str(name).strip().lower() in ("none", "null", "off", "false", ""):
        logger.info("No scheduler configured → constant learning rate.")
        return None
    if name in ("warmup_multi_step", "multi_step"):
        return build_scheduler(
            optimizer,
            name=name,
            milestones=cfg.scheduler.milestones,
            gamma=cfg.scheduler.gamma,
            warmup_epochs=cfg.scheduler.warmup_epochs,
            warmup_start_factor=cfg.scheduler.warmup_start_factor,
        )
    if name in ("warmup_cosine", "cosine"):
        return build_scheduler(
            optimizer,
            name=name,
            total_epochs=cfg.training.total_epochs,
            warmup_epochs=cfg.scheduler.warmup_epochs,
            warmup_start_factor=cfg.scheduler.warmup_start_factor,
            eta_min=getattr(cfg.scheduler, "eta_min", 0.0),
        )
    raise ValueError(f"Unknown scheduler: {name}")


# =============================================================================
# Training / Validation loops
# =============================================================================


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    accum_steps: int,
    log_every_n_steps: int,
    sampler: Any,
) -> Dict[str, float]:
    """One training epoch with gradient accumulation.

    A progress line (epoch %% + ETA + running losses) is emitted every
    ``log_every_n_steps`` steps. The live tqdm bar carries its own ETA for
    interactive runs.
    """
    model.train()
    tracker = MetricTracker()

    # Deterministic shuffling within an epoch
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)

    n_steps = len(loader)
    iterator = tqdm(
        loader,
        leave=False,
        desc=f"Epoch {epoch + 1}/{total_epochs}",
        total=n_steps,
        dynamic_ncols=True,
    )

    optimizer.zero_grad(set_to_none=True)
    has_pending_grads = False  # set on backward, cleared on optimizer.step
    epoch_t0 = time.time()  # for per-epoch progress %% + ETA in the periodic log

    for step, batch in enumerate(iterator):
        imgs, labels = batch[0], batch[1]
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(imgs)
        if not isinstance(outputs, tuple):
            raise RuntimeError(
                "Model must return (logits, features). "
                "Set model.loss='softmax_triplet' in the config."
            )
        logits, feats = outputs
        loss, logs = criterion(logits, feats, labels)

        # Scale for accumulation: summing accum_steps mini-batches of (loss/accum_steps)
        # gives the same gradient as one big batch's mean loss.
        scaled_loss = loss / accum_steps
        scaled_loss.backward()
        has_pending_grads = True

        if (step + 1) % accum_steps == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            has_pending_grads = False

        tracker.update(logs, n=imgs.size(0))

        # Live tqdm postfix
        iterator.set_postfix(
            loss=f"{tracker.avg('loss'):.4f}",
            ce=f"{tracker.avg('loss_ce'):.4f}",
            tri=f"{tracker.avg('loss_triplet'):.4f}",
            act=f"{tracker.avg('active_triplets'):.0%}",
        )

        # Periodic detailed step log via tqdm.write (preserves the bar). It
        # carries epoch %% + ETA so it doubles as the progress indicator in
        # headless / non-TTY runs where the live tqdm bar is disabled.
        if (step + 1) % log_every_n_steps == 0:
            done = step + 1
            elapsed = time.time() - epoch_t0
            rate = done / max(elapsed, 1e-9)  # steps per second
            eta = (n_steps - done) / rate if rate > 0 else 0.0
            pct = 100.0 * done / n_steps
            iterator.write(
                f"epoch {epoch + 1}/{total_epochs} | step {step + 1}/{n_steps} "
                f"({pct:4.1f}%) | ETA {format_time(eta)} | "
                f"loss={tracker.avg('loss'):.4f} | "
                f"ce={tracker.avg('loss_ce'):.4f} | "
                f"tri={tracker.avg('loss_triplet'):.4f} | "
                f"active={tracker.avg('active_triplets'):.2%}"
            )

    # Flush any leftover gradient accumulation at end of epoch
    if has_pending_grads:
        logger.debug(
            f"Flushing pending gradients at end of epoch {epoch + 1} "
            f"(last step did not reach accum_steps={accum_steps})"
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        has_pending_grads = False

    iterator.close()
    return tracker.to_dict()


@torch.no_grad()
def run_validation(
    model: torch.nn.Module,
    query_loader: DataLoader,
    gallery_loader: DataLoader,
    device: torch.device,
    metric: str,
    ranks: List[int],
    use_tta: bool,
    epoch: Optional[int] = None,
) -> Dict[str, float]:
    """Run validation per the Bag-of-Tricks Re-ID protocol.

    A ``tqdm`` progress bar is shown for each of the two extraction
    passes (query, then gallery). Both bars use ``leave=False`` so they
    disappear once validation completes — keeps the terminal clean.
    """
    desc_prefix = f"Val (ep {epoch + 1})" if epoch is not None else "Val"
    q_feats, q_pids, q_camids = extract_features(
        model,
        query_loader,
        device=device,
        use_tta=use_tta,
        desc=f"{desc_prefix} - query",
    )
    g_feats, g_pids, g_camids = extract_features(
        model,
        gallery_loader,
        device=device,
        use_tta=use_tta,
        desc=f"{desc_prefix} - gallery",
    )
    # Pass camera ids only when they are genuinely available (canonical
    # filenames). With camids = -1 everywhere the junk filter is a no-op,
    # so we simply skip it to keep the math identical to the no-camera case.
    use_cam = bool((q_camids >= 0).any() and (g_camids >= 0).any())
    return evaluate_features(
        query_features=q_feats,
        query_pids=q_pids,
        gallery_features=g_feats,
        gallery_pids=g_pids,
        query_camids=q_camids if use_cam else None,
        gallery_camids=g_camids if use_cam else None,
        metric=metric,
        ranks=tuple(ranks),
    )


# =============================================================================
# Plotting
# =============================================================================


def plot_history(history: Dict[str, List], output_path: Path) -> None:
    """Render train/val curves and save them as a PNG."""
    epochs = history.get("epoch", [])
    if not epochs:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- 1. Total train loss ---
    ax = axes[0, 0]
    ax.plot(
        epochs,
        history["train_loss"],
        color="tab:blue",
        linewidth=2,
        label="train total",
    )
    ax.set_title("Training loss (total)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # --- 2. Loss components ---
    ax = axes[0, 1]
    ax.plot(
        epochs, history["train_loss_ce"], color="tab:orange", linewidth=2, label="CE"
    )
    ax.plot(
        epochs,
        history["train_loss_triplet"],
        color="tab:red",
        linewidth=2,
        label="triplet",
    )
    ax2 = ax.twinx()
    ax2.plot(
        epochs,
        history["train_active_triplets"],
        color="tab:gray",
        linewidth=1,
        linestyle="--",
        label="active triplets",
    )
    ax2.set_ylabel("Active triplets fraction", color="tab:gray")
    ax2.set_ylim(0, 1.05)
    ax.set_title("Loss components & triplet activity")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")

    # --- 3. mAP ---
    ax = axes[1, 0]
    val_eps, val_maps = _filter_valid(epochs, history.get("val_mAP", []))
    if val_maps:
        ax.plot(
            val_eps, val_maps, marker="o", color="tab:green", linewidth=2, label="mAP"
        )
    ax.set_title("Validation mAP")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # --- 4. Rank-K ---
    ax = axes[1, 1]
    for k, color in zip((1, 5, 10), ("tab:purple", "tab:cyan", "tab:olive")):
        key = f"val_rank_{k}"
        if key not in history:
            continue
        eps_k, vals_k = _filter_valid(epochs, history[key])
        if vals_k:
            ax.plot(
                eps_k, vals_k, marker="o", color=color, linewidth=2, label=f"Rank-{k}"
            )
    ax.set_title("Validation Rank-K accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _filter_valid(epochs: List[int], values: List[Optional[float]]):
    """Filter (epoch, value) pairs where value is not None."""
    out_e, out_v = [], []
    for e, v in zip(epochs, values):
        if v is not None:
            out_e.append(e)
            out_v.append(v)
    return out_e, out_v


# =============================================================================
# Resume helper
# =============================================================================


def maybe_resume(
    cfg,
    model,
    optimizer,
    scheduler,
    device,
    checkpoint_dir: Path,
) -> Tuple[int, float, Dict[str, List]]:
    """Resolve the resume policy: checkpoint > pretrained_weights > fresh.

    Returns (start_epoch, best_metric, history).
    """
    empty_history: Dict[str, List] = {
        "epoch": [],
        "train_loss": [],
        "train_loss_ce": [],
        "train_loss_triplet": [],
        "train_active_triplets": [],
        "val_mAP": [],
        "val_rank_1": [],
        "val_rank_5": [],
        "val_rank_10": [],
    }

    resume_setting = getattr(cfg.checkpoint, "resume", "auto")

    resume_from: Optional[Path] = None
    if resume_setting == "auto":
        resume_from = find_latest_checkpoint(checkpoint_dir)
    elif resume_setting and str(resume_setting).lower() not in ("none", "null"):
        resume_from = Path(resume_setting)
        if not resume_from.is_file():
            logger.warning(
                f"resume='{resume_from}' not found, falling back to pretrained_weights"
            )
            resume_from = None

    # ---- Priority 1: checkpoint (full state, including optimizer/scheduler) ----
    if resume_from is not None:
        logger.info(f"Resuming from checkpoint: {resume_from}")
        state = load_checkpoint(resume_from, model, optimizer, scheduler, device=device)
        start_epoch = int(state.get("epoch", -1)) + 1
        best_metric = float(state.get("best_metric", -float("inf")))
        history = state.get("history", empty_history) or empty_history
        logger.success(
            f"Resumed at epoch {start_epoch}, best_metric={best_metric:.4f}, "
            f"{len(history['epoch'])} epochs in history"
        )
        return start_epoch, best_metric, history

    # ---- Priority 2: pretrained_weights (weights only, fresh training state) ----
    pretrained_path = getattr(cfg.model, "pretrained_weights", None)
    if pretrained_path:
        pretrained = Path(pretrained_path)
        if pretrained.is_file():
            logger.info(f"Loading pretrained weights: {pretrained}")
            load_checkpoint(pretrained, model=model, device=device, strict=False)
            logger.success(
                "Pretrained weights loaded (optimizer and scheduler kept fresh)"
            )
        else:
            logger.warning(
                f"pretrained_weights specified but file not found: {pretrained}. "
                f"Starting from scratch."
            )

    # ---- Priority 3: fresh ----
    logger.info("Starting training from scratch")
    return 0, -float("inf"), empty_history


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Re-ID model for DeepSORT")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to YAML training configuration",
    )
    args = parser.parse_args()

    # ----- Config & output dir -----
    cfg = load_config(args.config)
    validate_config(cfg)
    output_dir = setup_output_dir(cfg.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    plots_dir = output_dir / "plots"
    history_path = output_dir / "history.json"

    # ----- Logger -----
    setup_training_logger(output_dir, debug=getattr(cfg.training, "debug", False))
    logger.info("=" * 70)
    logger.info("DeepSORT Re-ID Training")
    logger.info("=" * 70)
    logger.info(f"Config:       {args.config}")
    logger.info(f"Output dir:   {output_dir.resolve()}")
    log_config(cfg)

    # ----- Reproducibility & device -----
    set_seed(cfg.seed, deterministic=getattr(cfg, "deterministic", False))
    if str(cfg.device).lower() == "auto":
        device = get_device()
    else:
        device = torch.device(cfg.device)
    logger.info(f"Device: {device}")

    # ----- CPU thread tuning -----
    # On a CPU-only box the intra-op thread count strongly affects throughput.
    # Hyper-threading often hurts compute-bound conv workloads, so the optimum
    # is usually the number of PHYSICAL cores, not logical ones. Configurable
    # via `training.num_threads`; default leaves PyTorch's choice untouched.
    num_threads = getattr(cfg.training, "num_threads", None)
    if num_threads:
        torch.set_num_threads(int(num_threads))
        logger.info(
            f"torch.set_num_threads({num_threads}) "
            f"(physical-core count is usually optimal on CPU)"
        )

    # ----- Data -----
    logger.info("Building datasets and dataloaders ...")
    train_loader, query_loader, gallery_loader, train_set, sampler = build_dataloaders(
        cfg
    )
    num_classes = train_set.num_identities
    logger.info(
        f"  train:   {len(train_set):>6d} samples / {num_classes} identities "
        f"({len(train_loader)} batches of {cfg.training.batch_size})"
    )
    logger.info(f"  query:   {len(query_loader.dataset):>6d} samples")
    logger.info(f"  gallery: {len(gallery_loader.dataset):>6d} samples")

    # ----- Model -----
    logger.info("Building model ...")
    model = build_model(cfg, num_classes=num_classes).to(device)
    try:
        info = torchinfo_summary(
            model,
            input_size=(1, 3, cfg.data.height, cfg.data.width),
            depth=3,
            col_names=("input_size", "output_size", "num_params"),
            verbose=0,
            device=device,
        )
        logger.info(f"Model architecture:\n{info}")
    except Exception as exc:  # pragma: no cover
        logger.warning(f"torchinfo.summary failed ({exc}); falling back to repr")
        logger.info(f"Model:\n{model}")
    logger.info(f"Trainable parameters: {count_parameters(model) / 1e6:.2f}M")

    # ----- Optimizer, scheduler, criterion -----
    # Build optional fine-tuning controls from the config.
    # Two complementary mechanisms:
    #   - `frozen_patterns`: hard freezing (params drop out of the graph).
    #   - `layer_lr_multipliers`: soft control (low LR on backbone, etc).
    #
    # `training.freeze_feature_layers: true` is a convenience shortcut
    # that freezes the entire feature extractor of OSNet (stem + 4 conv
    # stages), leaving only fc + bnneck + classifier trainable.
    frozen_patterns: list = list(
        namespace_to_dict(getattr(cfg.optimizer, "frozen_patterns", None) or [])
        if hasattr(cfg.optimizer, "frozen_patterns")
        else []
    )
    if getattr(cfg.training, "freeze_feature_layers", False):
        # OSNet feature-extractor pattern: stem (conv1) + 3 stages (conv2..conv4)
        # + the final pointwise (conv5). The MaxPool (maxpool) has no
        # parameters so we don't bother.
        for pat in ("conv1.*", "conv2.*", "conv3.*", "conv4.*", "conv5.*"):
            if pat not in frozen_patterns:
                frozen_patterns.append(pat)
        logger.info("freeze_feature_layers=True: freezing conv1..conv5 of OSNet")

    layer_lr_multipliers = getattr(cfg.optimizer, "layer_lr_multipliers", None)
    if layer_lr_multipliers is not None:
        # The YAML loader produces SimpleNamespace; convert to plain dict
        # so we can iterate it. Preserving insertion order matters for
        # pattern priority (first match wins).
        layer_lr_multipliers = namespace_to_dict(layer_lr_multipliers)
        if not isinstance(layer_lr_multipliers, dict) or not layer_lr_multipliers:
            layer_lr_multipliers = None

    optimizer = build_optimizer(
        model,
        name=cfg.optimizer.name,
        lr=cfg.optimizer.lr,
        weight_decay=cfg.optimizer.weight_decay,
        momentum=getattr(cfg.optimizer, "momentum", 0.9),
        no_decay_on_norm_and_bias=getattr(
            cfg.optimizer, "no_decay_on_norm_and_bias", True
        ),
        layer_lr_multipliers=layer_lr_multipliers,
        frozen_patterns=frozen_patterns or None,
    )

    # Log each parameter group's effective configuration. This is the
    # single most useful diagnostic when fine-tuning: it lets you see
    # AT A GLANCE whether your freezing/LR config is doing what you think.
    logger.info("Optimizer parameter groups:")
    for i, g in enumerate(optimizer.param_groups):
        n_params = sum(p.numel() for p in g["params"])
        logger.info(
            f"  group {i}: {n_params / 1e6:7.3f}M params  "
            f"lr={g['lr']:.2e} (×{g.get('lr_mult', 1.0):.2f})  "
            f"wd={g['weight_decay']:.0e}"
        )

    scheduler = build_scheduler_from_cfg(optimizer, cfg)
    criterion = ReIDLoss(
        num_classes=num_classes,
        margin=cfg.loss.margin,
        epsilon=cfg.loss.epsilon,
        ce_weight=cfg.loss.ce_weight,
        triplet_weight=cfg.loss.triplet_weight,
        use_label_smooth=getattr(cfg.loss, "use_label_smooth", True),
        triplet_distance=getattr(cfg.loss, "triplet_distance", "euclidean"),
        soft_margin=getattr(cfg.loss, "soft_margin", False),
    ).to(device)

    # ----- Resume / pretrained -----
    start_epoch, best_metric, history = maybe_resume(
        cfg,
        model,
        optimizer,
        scheduler,
        device,
        checkpoint_dir,
    )

    # ----- Training loop -----
    total_epochs = cfg.training.total_epochs
    accum_steps = cfg.training.accum_steps
    log_every = cfg.training.log_every_n_steps
    eval_freq = cfg.training.eval_freq
    save_every = cfg.checkpoint.save_every_n_epochs
    val_metric = (
        getattr(cfg.validation, "metric", "cosine")
        if hasattr(cfg, "validation")
        else "cosine"
    )
    val_ranks = (
        list(getattr(cfg.validation, "ranks", [1, 5, 10, 20]))
        if hasattr(cfg, "validation")
        else [1, 5, 10, 20]
    )
    val_tta = (
        getattr(cfg.validation, "use_tta", True) if hasattr(cfg, "validation") else True
    )

    if accum_steps > 1:
        eff_bs = cfg.training.batch_size * accum_steps
        logger.info(
            f"Gradient accumulation: {accum_steps} micro-steps → "
            f"effective batch size = {eff_bs}"
        )

    cfg_dict = namespace_to_dict(cfg)
    t_start = time.time()

    for epoch in range(start_epoch, total_epochs):
        ep_t0 = time.time()

        # ---- Train ----
        train_logs = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epoch=epoch,
            total_epochs=total_epochs,
            accum_steps=accum_steps,
            log_every_n_steps=log_every,
            sampler=sampler,
        )

        # ---- Scheduler step (epoch-based) ----
        if scheduler is not None:
            scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # ---- Validate ----
        val_metrics: Dict[str, float] = {}
        do_eval = ((epoch + 1) % eval_freq == 0) or (epoch + 1 == total_epochs)
        if do_eval:
            logger.info("Running validation...")
            val_metrics = run_validation(
                model,
                query_loader,
                gallery_loader,
                device,
                metric=val_metric,
                ranks=val_ranks,
                use_tta=val_tta,
                epoch=epoch,
            )
            logger.info(
                f"Validation epoch {epoch + 1}: "
                f"mAP={val_metrics['mAP']:.4f} | "
                f"Rank-1={val_metrics.get('rank_1', 0):.4f} | "
                f"Rank-5={val_metrics.get('rank_5', 0):.4f} | "
                f"Rank-10={val_metrics.get('rank_10', 0):.4f}"
            )

        # ---- History ----
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_logs.get("loss", 0.0))
        history["train_loss_ce"].append(train_logs.get("loss_ce", 0.0))
        history["train_loss_triplet"].append(train_logs.get("loss_triplet", 0.0))
        history["train_active_triplets"].append(train_logs.get("active_triplets", 0.0))
        history["val_mAP"].append(val_metrics.get("mAP") if val_metrics else None)
        history["val_rank_1"].append(val_metrics.get("rank_1") if val_metrics else None)
        history["val_rank_5"].append(val_metrics.get("rank_5") if val_metrics else None)
        history["val_rank_10"].append(
            val_metrics.get("rank_10") if val_metrics else None
        )

        # ---- Plot curves & save history.json ----
        try:
            plot_history(history, plots_dir / "training_curves.png")
        except Exception as exc:  # pragma: no cover
            logger.warning(f"Could not plot training curves: {exc}")
        try:
            with open(history_path, "w", encoding="utf-8") as fh:
                json.dump(history, fh, indent=2)
        except OSError as exc:  # pragma: no cover
            logger.warning(f"Could not save history.json: {exc}")

        # ---- Epoch summary ----
        ep_time = time.time() - ep_t0
        logger.info(
            f"Epoch {epoch + 1}/{total_epochs} finished in {format_time(ep_time)} | "
            f"lr={current_lr:.2e} | train_loss={train_logs.get('loss', 0.0):.4f}"
        )

        # ---- Best model ----
        # Must run BEFORE the checkpoint save so the checkpoint records the
        # up-to-date best_metric. Otherwise, on an epoch that sets a new best,
        # the checkpoint would store the previous (stale) best_metric and a
        # later resume would track the best precision one epoch behind.
        if val_metrics:
            current = val_metrics["mAP"]
            if current > best_metric:
                best_metric = current
                save_best_model(
                    state={
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "best_metric": best_metric,
                        "config": cfg_dict,
                    },
                    checkpoint_dir=checkpoint_dir,
                    filename=cfg.checkpoint.best_filename,
                )
                logger.success(
                    f"New best model! mAP={best_metric:.4f} → "
                    f"{checkpoint_dir / cfg.checkpoint.best_filename}"
                )

        # ---- Checkpoint with rotation ----
        # Saved after the best-model update so `best_metric` here is current.
        if save_every > 0 and (epoch + 1) % save_every == 0:
            ckpt_path = save_checkpoint(
                state={
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "best_metric": best_metric,
                    "history": history,
                    "config": cfg_dict,
                },
                checkpoint_dir=checkpoint_dir,
                epoch=epoch,
                max_checkpoints=cfg.checkpoint.max_checkpoints,
            )
            logger.debug(f"Saved checkpoint: {ckpt_path.name}")

    total_time = time.time() - t_start
    logger.success("=" * 70)
    logger.success(f"Training finished in {format_time(total_time)}")
    logger.success(f"Best validation mAP: {best_metric:.4f}")
    logger.success(f"Outputs: {output_dir.resolve()}")
    logger.success("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user (Ctrl-C)")
        sys.exit(130)
