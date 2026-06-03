"""Entrypoint-specific helpers: YAML config loading, validation, logger setup."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Union

import yaml
from loguru import logger
from tqdm import tqdm


__all__ = [
    "load_config",
    "validate_config",
    "namespace_to_dict",
    "setup_output_dir",
    "setup_training_logger",
    "log_config",
]


PathLike = Union[str, Path]


# =============================================================================
# Config (YAML -> nested SimpleNamespace, for attribute-style access)
# =============================================================================

def _dict_to_namespace(obj: Any) -> Any:
    """Recursively convert dicts to SimpleNamespace for attribute access."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _dict_to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_dict_to_namespace(item) for item in obj]
    return obj


def namespace_to_dict(obj: Any) -> Any:
    """Reverse: convert nested SimpleNamespace back to plain dict / list."""
    if isinstance(obj, SimpleNamespace):
        return {k: namespace_to_dict(v) for k, v in vars(obj).items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [namespace_to_dict(item) for item in obj]
    return obj


def load_config(path: PathLike) -> SimpleNamespace:
    """Load a YAML file and return a nested ``SimpleNamespace``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")
    return _dict_to_namespace(raw)


def _has_key(cfg: SimpleNamespace, dotted_key: str) -> bool:
    obj: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(obj, SimpleNamespace) or not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True


def validate_config(cfg: SimpleNamespace) -> None:
    """Sanity-check required keys and a few value constraints."""
    required: Iterable[str] = (
        "output_dir",
        "seed",
        "device",
        "data.root", "data.val_ratio", "data.height", "data.width",
        "data.num_workers",
        "model.name",
        "loss.margin", "loss.epsilon",
        "optimizer.name", "optimizer.lr", "optimizer.weight_decay",
        # NOTE: the scheduler block is OPTIONAL — comment it out in the YAML to
        # train with a constant learning rate. Its keys are validated below only
        # when a scheduler is actually configured.
        "training.total_epochs", "training.batch_size", "training.num_instances",
        "training.accum_steps", "training.log_every_n_steps", "training.eval_freq",
        "checkpoint.max_checkpoints", "checkpoint.best_filename",
        "checkpoint.save_every_n_epochs",
    )
    missing = [k for k in required if not _has_key(cfg, k)]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    # Value constraints
    if cfg.training.batch_size % cfg.training.num_instances != 0:
        raise ValueError(
            f"batch_size ({cfg.training.batch_size}) must be divisible by "
            f"num_instances ({cfg.training.num_instances})"
        )
    if cfg.training.accum_steps < 1:
        raise ValueError(f"accum_steps must be >= 1, got {cfg.training.accum_steps}")
    if not 0.0 < cfg.data.val_ratio < 1.0:
        raise ValueError(f"data.val_ratio must be in (0, 1), got {cfg.data.val_ratio}")
    # Scheduler is optional. Only validate its keys when it is configured
    # (block present AND scheduler.name set to a real scheduler).
    if _has_key(cfg, "scheduler.name"):
        sched_name = str(cfg.scheduler.name).strip().lower()
        if sched_name not in ("none", "null", "off", "false", ""):
            if not _has_key(cfg, "scheduler.warmup_epochs"):
                raise ValueError(
                    "scheduler.warmup_epochs is required when a scheduler is set"
                )
            if sched_name in ("warmup_multi_step", "multi_step"):
                if not _has_key(cfg, "scheduler.milestones"):
                    raise ValueError(
                        "scheduler.milestones is required for warmup_multi_step"
                    )
                if cfg.scheduler.milestones[0] <= cfg.scheduler.warmup_epochs:
                    raise ValueError(
                        f"First milestone ({cfg.scheduler.milestones[0]}) must be > "
                        f"warmup_epochs ({cfg.scheduler.warmup_epochs})"
                    )


# =============================================================================
# Output directory
# =============================================================================

def setup_output_dir(output_dir: PathLike) -> Path:
    """Create ``output_dir`` and its standard subfolders.

    Layout:
        output_dir/
        ├── checkpoints/      (epoch_*.pth + best.pth)
        ├── plots/            (training_curves.png)
        ├── logs/             (train_*.log)
        └── history.json      (training history, written at every epoch)
    """
    output_dir = Path(output_dir)
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output_dir / "plots").mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    return output_dir


# =============================================================================
# Loguru setup (tqdm-aware)
# =============================================================================

def _tqdm_sink(message: str) -> None:
    """Route a loguru message through tqdm.write so it doesn't break bars."""
    tqdm.write(message, end="")


def setup_training_logger(output_dir: PathLike, debug: bool = False) -> Any:
    """Configure loguru for a training run.

    Console output is routed through ``tqdm.write`` so log lines never
    overwrite an active ``tqdm`` progress bar. File output uses a longer,
    timestamped format. Returns the loguru ``logger`` (the same singleton).
    """
    output_dir = Path(output_dir)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()

    level = "DEBUG" if debug else "INFO"

    # Custom level icons / colors (cosmetic)
    for name, color, icon in (
        ("DEBUG",   "<white>",  "[dbg]"),
        ("INFO",    "<blue>",   "[i]  "),
        ("SUCCESS", "<green>",  "[+]  "),
        ("WARNING", "<yellow>", "[!]  "),
        ("ERROR",   "<red>",    "[x]  "),
        ("CRITICAL","<red>",    "[X]  "),
    ):
        try:
            logger.level(name, color=color, icon=icon)
        except (TypeError, ValueError):
            pass

    console_fmt = (
        "<level>{level.icon}</level> "
        "<green>[{time:HH:mm:ss}]</green> "
        "{message}"
    )
    logger.add(
        _tqdm_sink,
        level=level,
        format=console_fmt,
        colorize=True,
        enqueue=False,        # the sink is fast and runs in-thread; safe enough
    )

    file_fmt = (
        "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
        "{name}:{function}:{line} | {message}"
    )
    logger.add(
        log_dir / "train_{time:YYYY-MM-DD_HH-mm-ss}.log",
        level=level,
        format=file_fmt,
        rotation="500 MB",
        retention="30 days",
        enqueue=True,
        backtrace=True,
        diagnose=debug,
    )

    return logger


def log_config(cfg: SimpleNamespace) -> None:
    """Log the full config as a YAML block."""
    cfg_dict = namespace_to_dict(cfg)
    yaml_str = yaml.safe_dump(cfg_dict, sort_keys=False, default_flow_style=False)
    logger.info(f"Configuration:\n{yaml_str.rstrip()}")
