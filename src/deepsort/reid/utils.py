"""General-purpose utilities for Re-ID training.

Contents:
    - Reproducibility helpers (set_seed, get_device)
    - Metric tracking (AverageMeter, MetricTracker)
    - Model introspection (count_parameters, format_time)
    - Checkpointing (save_checkpoint, load_checkpoint)
    - Dataset splitting (split_query_gallery, make_train_val_split)
"""
from __future__ import annotations

import os
import re
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset


PathLike = Union[str, Path]


__all__ = [
    "set_seed",
    "get_device",
    "AverageMeter",
    "MetricTracker",
    "count_parameters",
    "format_time",
    "save_checkpoint",
    "save_best_model",
    "load_checkpoint",
    "find_latest_checkpoint",
    "split_query_gallery",
    "make_train_val_split",
]


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed every RNG used by the training stack.

    Args:
        seed: non-negative integer.
        deterministic: if True, force cuDNN to use deterministic algorithms
            and disable autotuning. Adds ~10-20% runtime overhead but makes
            results bit-exact across runs (useful for A/B comparisons).
    """
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Available since torch 1.8; raises on non-deterministic ops.
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, RuntimeError):
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device when available and requested, else CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# =============================================================================
# Metric tracking
# =============================================================================

class AverageMeter:
    """Track a running scalar average. Standard tool from CV training code.

    Attributes:
        val: last observed value.
        avg: running average since the last reset.
        sum: cumulated sum.
        count: total weight (typically batch sizes summed).
    """

    __slots__ = ("name", "fmt", "val", "avg", "sum", "count")

    def __init__(self, name: str = "", fmt: str = ".4f") -> None:
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += self.val * n
        self.count += n
        self.avg = self.sum / max(1, self.count)

    def __str__(self) -> str:
        formatted = format(self.avg, self.fmt)
        return f"{self.name}={formatted}" if self.name else formatted


class MetricTracker:
    """Track multiple named metrics with one ``AverageMeter`` each.

    Accepts either ``(name, value)`` pairs or a dict — which means you can
    feed the dict returned by ``ReIDLoss.forward()`` directly::

        tracker = MetricTracker()
        for batch in loader:
            loss, logs = criterion(*model(imgs), labels)
            tracker.update(logs, n=imgs.size(0))
    """

    def __init__(self) -> None:
        self.meters: Dict[str, AverageMeter] = {}

    def update(
        self,
        name_or_dict: Union[str, Dict[str, float]],
        value: Optional[float] = None,
        n: int = 1,
    ) -> None:
        if isinstance(name_or_dict, dict):
            for k, v in name_or_dict.items():
                self._update_one(k, float(v), n)
        else:
            if value is None:
                raise ValueError("value must be provided when passing a name")
            self._update_one(name_or_dict, float(value), n)

    def _update_one(self, name: str, value: float, n: int) -> None:
        if name not in self.meters:
            self.meters[name] = AverageMeter(name=name)
        self.meters[name].update(value, n)

    def reset(self) -> None:
        for m in self.meters.values():
            m.reset()

    def avg(self, name: str) -> float:
        return self.meters[name].avg if name in self.meters else 0.0

    def to_dict(self) -> Dict[str, float]:
        return {name: m.avg for name, m in self.meters.items()}

    def __getitem__(self, name: str) -> AverageMeter:
        return self.meters[name]

    def __contains__(self, name: str) -> bool:
        return name in self.meters

    def __str__(self) -> str:
        return "  ".join(str(m) for m in self.meters.values())


# =============================================================================
# Model introspection
# =============================================================================

def count_parameters(model: nn.Module, only_trainable: bool = True) -> int:
    """Return the number of parameters in a model."""
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def format_time(seconds: float) -> str:
    """Format a duration as ``H:MM:SS`` (or ``M:SS`` if under an hour)."""
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"


# =============================================================================
# Checkpointing
# =============================================================================

# Filename pattern used by save_checkpoint. The 4-digit zero-padding lets
# us sort lexicographically up to 9999 epochs.
_CHECKPOINT_FILENAME_FMT = "epoch_{epoch:04d}.pth"
_CHECKPOINT_FILENAME_RE = re.compile(r"^epoch_(\d+)\.pth$")


def save_checkpoint(
    state: Dict[str, Any],
    checkpoint_dir: PathLike,
    epoch: int,
    max_checkpoints: int = 5,
) -> Path:
    """Save the full training state for one epoch, with rotation.

    The file is written as ``<checkpoint_dir>/epoch_<epoch:04d>.pth``. After
    a successful write, older checkpoints in the same directory are removed
    so that at most ``max_checkpoints`` files remain (the newest ones).

    The ``state`` dict is fully user-controlled — typical content for a
    Re-ID training loop:

        {
            "epoch":        int,
            "model":        model.state_dict(),
            "optimizer":    optimizer.state_dict(),
            "scheduler":    scheduler.state_dict(),
            "best_metric":  float,
            "config":       dict,
        }

    Args:
        state: dict of objects to persist.
        checkpoint_dir: target directory. Created if it does not exist.
        epoch: epoch number, used in the filename.
        max_checkpoints: keep at most this many ``epoch_*.pth`` files in
            ``checkpoint_dir``. Set to ``0`` to disable rotation (keep all).

    Returns:
        Path to the file that was just written.
    """
    if max_checkpoints < 0:
        raise ValueError(f"max_checkpoints must be >= 0, got {max_checkpoints}")
    if epoch < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch}")

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    filepath = checkpoint_dir / _CHECKPOINT_FILENAME_FMT.format(epoch=epoch)

    # Atomic write: write to .tmp then rename. Avoids corrupted checkpoints
    # if the process is killed mid-save.
    tmp_path = filepath.with_suffix(filepath.suffix + ".tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(filepath)

    # Rotate older checkpoints. We list AFTER the write so the just-written
    # file is included in the count and never accidentally deleted.
    if max_checkpoints > 0:
        existing = _list_epoch_checkpoints(checkpoint_dir)
        excess = len(existing) - max_checkpoints
        if excess > 0:
            for _, old_path in existing[:excess]:
                try:
                    old_path.unlink()
                except OSError as err:
                    # Non-fatal: print a warning, keep training.
                    import warnings
                    warnings.warn(f"Could not remove old checkpoint {old_path}: {err}")

    return filepath


def save_best_model(
    state: Dict[str, Any],
    checkpoint_dir: PathLike,
    filename: str = "best.pth",
) -> Path:
    """Save the best-so-far model snapshot.

    Always writes to ``<checkpoint_dir>/<filename>``, overwriting any
    previous best. No rotation is applied — there is one and only one
    "best" file at a time.

    For deployment / inference you typically only need ``state['model']``,
    but storing the full state (epoch, metric, config) makes the file
    self-documenting and supports resuming from best if needed.

    Args:
        state: dict to persist. Typically includes ``'model'`` and
            ``'best_metric'`` at the minimum.
        checkpoint_dir: target directory. Created if missing.
        filename: name of the best-model file inside ``checkpoint_dir``.

    Returns:
        Path to the file that was just written.
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    filepath = checkpoint_dir / filename

    tmp_path = filepath.with_suffix(filepath.suffix + ".tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(filepath)
    return filepath


def load_checkpoint(
    filepath: PathLike,
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Union[str, torch.device] = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    """Load a checkpoint and restore the given components.

    Args:
        filepath: path to a ``.pth`` checkpoint produced by ``save_checkpoint``
            or ``save_best_model``.
        model: if given, ``state['model']`` is loaded into it. The
            ``'module.'`` DDP prefix is stripped automatically.
        optimizer: if given, its state is restored from ``state['optimizer']``.
        scheduler: if given, restored from ``state['scheduler']``.
        device: ``map_location`` for ``torch.load``.
        strict: forwarded to ``model.load_state_dict``.

    Returns:
        The full state dict (so the caller can read ``epoch``, ``best_metric``,
        ``config``, and any other keys that were stored).
    """
    filepath = Path(filepath)
    if not filepath.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")

    # weights_only=False because we persist optimizer / scheduler state.
    state = torch.load(filepath, map_location=device, weights_only=False)

    if model is not None and "model" in state:
        sd = state["model"]
        if any(k.startswith("module.") for k in sd):
            sd = {k.removeprefix("module."): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=strict)
        if not strict and (missing or unexpected):
            import warnings
            if missing:
                warnings.warn(f"Missing keys when loading checkpoint: {missing}")
            if unexpected:
                warnings.warn(f"Unexpected keys when loading checkpoint: {unexpected}")

    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])

    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])

    return state


def find_latest_checkpoint(checkpoint_dir: PathLike) -> Optional[Path]:
    """Return the most recent ``epoch_*.pth`` file in ``checkpoint_dir``.

    Useful at the start of training to auto-resume from the last checkpoint::

        latest = find_latest_checkpoint(cfg.checkpoint_dir)
        start_epoch = 0
        if latest is not None:
            state = load_checkpoint(latest, model, optimizer, scheduler, device)
            start_epoch = state["epoch"] + 1

    Returns ``None`` if the directory does not exist or contains no checkpoint.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        return None
    existing = _list_epoch_checkpoints(checkpoint_dir)
    return existing[-1][1] if existing else None


def _list_epoch_checkpoints(checkpoint_dir: Path) -> List[Tuple[int, Path]]:
    """Return ``[(epoch, path), ...]`` sorted by epoch ascending.

    Only files matching the ``epoch_<digits>.pth`` pattern are considered,
    so ``best.pth`` and any other files in the directory are ignored.
    """
    items: List[Tuple[int, Path]] = []
    for entry in checkpoint_dir.iterdir():
        if not entry.is_file():
            continue
        m = _CHECKPOINT_FILENAME_RE.match(entry.name)
        if m is not None:
            items.append((int(m.group(1)), entry))
    items.sort(key=lambda x: x[0])
    return items


# =============================================================================
# Dataset splitting helpers
# =============================================================================

def split_query_gallery(
    dataset,
    num_query_per_id: int = 1,
    seed: Optional[int] = None,
) -> Tuple[Subset, Subset]:
    """Split a Re-ID validation dataset into ``query`` and ``gallery`` subsets.

    For each identity, ``num_query_per_id`` randomly chosen samples become
    query and the rest become gallery. Identities with fewer than
    ``num_query_per_id + 1`` samples are dropped from both subsets (no
    valid match would exist otherwise).

    Args:
        dataset: a dataset exposing a ``labels: List[int]`` attribute (our
            ``ReIDDataset`` does).
        num_query_per_id: number of query samples per identity.
        seed: optional seed for the per-identity shuffle.

    Returns:
        ``(query_subset, gallery_subset)`` as ``torch.utils.data.Subset``
        instances wrapping ``dataset``.
    """
    if not hasattr(dataset, "labels"):
        raise AttributeError(
            "dataset must expose a 'labels' attribute (list of per-sample ints)"
        )
    if num_query_per_id < 1:
        raise ValueError(f"num_query_per_id must be >= 1, got {num_query_per_id}")

    rng = random.Random(seed)

    indices_by_label: Dict[int, List[int]] = defaultdict(list)
    for idx, label in enumerate(dataset.labels):
        indices_by_label[label].append(idx)

    query_indices: List[int] = []
    gallery_indices: List[int] = []
    skipped_ids = 0

    for label, indices in indices_by_label.items():
        if len(indices) < num_query_per_id + 1:
            skipped_ids += 1
            continue
        shuffled = list(indices)
        rng.shuffle(shuffled)
        query_indices.extend(shuffled[:num_query_per_id])
        gallery_indices.extend(shuffled[num_query_per_id:])

    if not query_indices or not gallery_indices:
        raise RuntimeError(
            f"Could not build a valid query/gallery split "
            f"(skipped {skipped_ids} identities for lack of samples). "
            f"Lower num_query_per_id or check the dataset."
        )

    return Subset(dataset, query_indices), Subset(dataset, gallery_indices)


def make_train_val_split(
    root: PathLike,
    val_ratio: float = 0.2,
    num_query_per_id: int = 1,
    transform_train: Optional[Callable] = None,
    transform_eval: Optional[Callable] = None,
    min_samples_per_id_train: int = 2,
    min_samples_per_id_val: Optional[int] = None,
    seed: int = 42,
):
    """Split a Re-ID directory into train / val_query / val_gallery datasets.

    Identity sets are kept **strictly disjoint** between train and val (the
    correct Re-ID protocol: evaluating on identities the model has seen
    inflates metrics).

    Within the validation identities, ``num_query_per_id`` images become
    queries and the rest become gallery.

    Args:
        root: path containing one folder per identity.
        val_ratio: fraction of identities reserved for validation.
        num_query_per_id: query samples per validation identity.
        transform_train: transform applied to train samples (augmented).
        transform_eval: transform applied to val samples (deterministic).
        min_samples_per_id_train: identities with fewer images are dropped
            from training.
        min_samples_per_id_val: identities with fewer images are dropped
            from validation. Defaults to ``num_query_per_id + 1``.
        seed: controls the identity assignment to train/val.

    Returns:
        ``(train_dataset, query_subset, gallery_subset)``.
    """
    # Local import to avoid circular reference if dataset.py later imports utils
    from .dataset import ReIDDataset, scan_reid_directory

    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    if min_samples_per_id_val is None:
        min_samples_per_id_val = num_query_per_id + 1

    # Inventory identities
    raw = scan_reid_directory(root)
    counts: Dict[str, int] = defaultdict(int)
    for _, identity in raw:
        counts[identity] += 1

    eligible = sorted(
        ident for ident, c in counts.items()
        if c >= min(min_samples_per_id_train, min_samples_per_id_val)
    )
    if len(eligible) < 2:
        raise RuntimeError(
            f"Need at least 2 identities, found {len(eligible)} "
            f"(after filtering by min sample count)"
        )

    # Disjoint identity split
    rng = random.Random(seed)
    shuffled = list(eligible)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_ratio)))
    n_val = min(n_val, len(shuffled) - 1)              # keep >= 1 train id
    val_ids = sorted(shuffled[:n_val])
    train_ids = sorted(shuffled[n_val:])

    # Build train dataset (apply per-set min sample filter)
    train_set = ReIDDataset(
        root=root,
        transform=transform_train,
        identities_subset=train_ids,
        min_samples_per_id=min_samples_per_id_train,
    )

    # Build val dataset, then split into query/gallery
    val_set = ReIDDataset(
        root=root,
        transform=transform_eval,
        identities_subset=val_ids,
        min_samples_per_id=min_samples_per_id_val,
    )
    query_subset, gallery_subset = split_query_gallery(
        val_set, num_query_per_id=num_query_per_id, seed=seed
    )

    return train_set, query_subset, gallery_subset


# =============================================================================
# Smoke test
# =============================================================================

if __name__ == "__main__":
    import tempfile
    from PIL import Image as PILImage

    # --- set_seed: reproducibility ---
    set_seed(42)
    a = torch.randn(5)
    set_seed(42)
    b = torch.randn(5)
    assert torch.allclose(a, b), "set_seed is not reproducible"
    print("set_seed OK")

    # --- AverageMeter ---
    m = AverageMeter("loss")
    m.update(0.5, n=2)
    m.update(1.0, n=3)
    expected = (0.5 * 2 + 1.0 * 3) / 5
    assert abs(m.avg - expected) < 1e-9, f"AvgMeter math wrong: {m.avg} vs {expected}"
    print(f"AverageMeter: {m}  (expected avg={expected:.4f})")

    # --- MetricTracker with dict update (mimics ReIDLoss output) ---
    t = MetricTracker()
    t.update({"loss": 0.5, "loss_ce": 0.4, "loss_triplet": 0.1, "active_triplets": 0.8}, n=64)
    t.update({"loss": 0.3, "loss_ce": 0.25, "loss_triplet": 0.05, "active_triplets": 0.6}, n=64)
    print(f"MetricTracker: {t}")
    assert "loss" in t and abs(t.avg("loss") - 0.4) < 1e-9
    print("MetricTracker OK")

    # --- format_time ---
    assert format_time(45) == "0:45"
    assert format_time(125) == "2:05"
    assert format_time(3725) == "1:02:05"
    print("format_time OK")

    # --- Checkpoint with rotation ---
    model = nn.Sequential(nn.Linear(10, 5), nn.BatchNorm1d(5))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(tmp) / "checkpoints"

        # Save 7 epochs with max_checkpoints=3 -> should keep only 3 newest
        for epoch in range(7):
            save_checkpoint(
                state={"epoch": epoch,
                       "model": model.state_dict(),
                       "optimizer": optimizer.state_dict(),
                       "best_metric": 0.5 + 0.05 * epoch},
                checkpoint_dir=ckpt_dir,
                epoch=epoch,
                max_checkpoints=3,
            )

        remaining = sorted(p.name for p in ckpt_dir.glob("epoch_*.pth"))
        assert remaining == ["epoch_0004.pth", "epoch_0005.pth", "epoch_0006.pth"], \
            f"Rotation failed: {remaining}"
        print(f"Rotation OK: kept {remaining}")

        # find_latest_checkpoint
        latest = find_latest_checkpoint(ckpt_dir)
        assert latest is not None and latest.name == "epoch_0006.pth"
        print(f"find_latest_checkpoint OK: {latest.name}")

        # save_best_model: lives alongside epoch files, never deleted by rotation
        save_best_model(
            state={"epoch": 5, "model": model.state_dict(), "best_metric": 0.91},
            checkpoint_dir=ckpt_dir,
            filename="best.pth",
        )
        assert (ckpt_dir / "best.pth").is_file()

        # Trigger more rotations: best.pth must NOT be touched
        for epoch in range(7, 12):
            save_checkpoint(
                state={"epoch": epoch, "model": model.state_dict()},
                checkpoint_dir=ckpt_dir,
                epoch=epoch,
                max_checkpoints=3,
            )
        remaining = sorted(p.name for p in ckpt_dir.glob("epoch_*.pth"))
        assert remaining == ["epoch_0009.pth", "epoch_0010.pth", "epoch_0011.pth"]
        assert (ckpt_dir / "best.pth").is_file(), "best.pth was deleted!"
        print("Rotation preserves best.pth: OK")

        # Roundtrip load
        model2 = nn.Sequential(nn.Linear(10, 5), nn.BatchNorm1d(5))
        state = load_checkpoint(ckpt_dir / "best.pth", model=model2)
        assert state["epoch"] == 5 and state["best_metric"] == 0.91
        print("load_checkpoint OK")

    # --- make_train_val_split + split_query_gallery on synthetic data ---
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # 30 identities x ~5 images each
        for pid in range(30):
            (tmp_path / f"id_{pid:04d}").mkdir()
            for k in range(4 + pid % 3):
                img = PILImage.new("RGB", (128, 256), color=(pid * 8, k * 50, 100))
                img.save(tmp_path / f"id_{pid:04d}" / f"img_{k:03d}.jpg")

        train_set, query, gallery = make_train_val_split(
            root=tmp_path,
            val_ratio=0.2,
            num_query_per_id=1,
            seed=0,
        )
        print(f"train: {len(train_set)} samples / {train_set.num_identities} ids")
        print(f"query:   {len(query)} samples")
        print(f"gallery: {len(gallery)} samples")

        # Identity sets must be disjoint
        train_ids = set(train_set.identities)
        val_dataset = query.dataset
        val_ids = set(val_dataset.identities)
        assert train_ids.isdisjoint(val_ids), \
            f"identity overlap: {train_ids & val_ids}"
        print(f"Disjoint identities OK  (train={len(train_ids)} val={len(val_ids)})")

    print("\nAll utils OK.")
