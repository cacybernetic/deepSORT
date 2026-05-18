"""Export a trained Re-ID model to ONNX (with L2 normalization in-graph).

Workflow:
    1. Load the checkpoint and recover the model architecture.
       Priority: config embedded in the checkpoint > config given in export.yaml.
    2. Rebuild the model in eval mode and wrap it with an L2-norm head.
    3. Trace it to ONNX with the requested opset, dynamic axes, and metadata.
    4. (Optional) Simplify the graph with onnxsim.
    5. (Optional) Verify by running both PyTorch and onnxruntime and comparing.

Usage::

    exportw --config configs/export.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from deepsort.reid.models import osnet as osnet_module
from deepsort.reid.entrypoints.utils import (
    load_config, log_config, setup_output_dir, setup_training_logger,
    namespace_to_dict,
)


# =============================================================================
# Inference wrapper
# =============================================================================

class ReIDExportWrapper(nn.Module):
    """Wraps OSNet for inference: feature output + optional L2 normalization."""

    def __init__(self, model: nn.Module, l2_normalize: bool = True) -> None:
        super().__init__()
        self.model = model
        self.l2_normalize = bool(l2_normalize)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.model(x)
        if self.l2_normalize:
            feat = F.normalize(feat, p=2, dim=1)
        return feat


# =============================================================================
# Helpers
# =============================================================================

def resolve_model_config(state: Dict[str, Any], fallback_cfg) -> Dict[str, Any]:
    """Recover the architecture configuration from the checkpoint or the fallback."""
    embedded = state.get("config")
    if isinstance(embedded, dict) and isinstance(embedded.get("model"), dict):
        logger.info("Using model architecture from checkpoint metadata")
        return embedded["model"]
    logger.warning(
        "Checkpoint has no embedded model config; falling back to export.yaml. "
        "Make sure the architecture matches the checkpoint!"
    )
    return namespace_to_dict(fallback_cfg)


def build_reid_model(model_cfg: Dict[str, Any], num_classes: int) -> nn.Module:
    """Instantiate the OSNet variant declared in ``model_cfg``."""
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


def infer_num_classes(state_dict: Dict[str, torch.Tensor]) -> int:
    """Read the classifier output dimension from the state dict."""
    for key in ("classifier.weight", "module.classifier.weight"):
        if key in state_dict:
            return int(state_dict[key].shape[0])
    raise RuntimeError(
        "Could not infer num_classes from the checkpoint: 'classifier.weight' missing. "
        "Was the model trained without a classifier head?"
    )


def write_metadata(onnx_path: Path, info: Dict[str, str]) -> None:
    """Embed key-value metadata into the ONNX file's ``metadata_props``."""
    import onnx
    model = onnx.load(str(onnx_path))
    # Drop existing entries we want to overwrite
    existing = {p.key for p in model.metadata_props}
    for k, v in info.items():
        if k in existing:
            for p in model.metadata_props:
                if p.key == k:
                    p.value = v
        else:
            entry = onnx.StringStringEntryProto(key=k, value=v)
            model.metadata_props.append(entry)
    onnx.save(model, str(onnx_path))


def simplify_onnx(onnx_path: Path) -> None:
    """Run onnxsim on the file in place."""
    import onnx
    from onnxsim import simplify

    model = onnx.load(str(onnx_path))
    model_sim, check = simplify(model)
    if not check:
        logger.warning("onnxsim reported that the simplified model failed validation; "
                       "keeping the un-simplified file.")
        return
    onnx.save(model_sim, str(onnx_path))


def verify_numerical(
    wrapper: nn.Module,
    onnx_path: Path,
    shape: Tuple[int, int, int, int],
    tolerance: float,
    device: torch.device,
) -> None:
    """Run a forward pass through both PyTorch and ONNX and compare outputs."""
    import onnxruntime as ort

    wrapper.eval()
    dummy = torch.randn(*shape, dtype=torch.float32, device=device)
    with torch.no_grad():
        out_torch = wrapper(dummy).cpu().numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    out_onnx = sess.run(None, {input_name: dummy.cpu().numpy()})[0]

    if out_torch.shape != out_onnx.shape:
        raise RuntimeError(
            f"Shape mismatch PyTorch={out_torch.shape} vs ONNX={out_onnx.shape}"
        )

    diff = np.abs(out_torch - out_onnx)
    max_d = float(diff.max())
    mean_d = float(diff.mean())
    rel = max_d / (np.abs(out_torch).max() + 1e-12)

    logger.info(
        f"Numerical check: max_abs_diff={max_d:.2e}, mean_abs_diff={mean_d:.2e}, "
        f"max_rel_diff={rel:.2e}, output_shape={out_torch.shape}"
    )
    if max_d > tolerance:
        logger.warning(
            f"PyTorch vs ONNX abs diff ({max_d:.2e}) exceeds tolerance ({tolerance:.0e}). "
            f"The export is likely usable but downstream results may differ slightly."
        )
    else:
        logger.success(f"PyTorch and ONNX outputs match within tolerance ({tolerance:.0e})")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Re-ID model to ONNX")
    parser.add_argument("--config", "-c", required=True, help="Path to export.yaml")
    args = parser.parse_args()

    # ----- Config & logger -----
    cfg = load_config(args.config)

    output_path = Path(cfg.output_path)
    output_dir = output_path.parent
    setup_output_dir(output_dir.parent)            # parent of /checkpoints
    setup_training_logger(output_dir.parent, debug=False)

    logger.info("=" * 70)
    logger.info("Re-ID ONNX export")
    logger.info("=" * 70)
    log_config(cfg)

    # ----- Load checkpoint -----
    ckpt_path = Path(cfg.checkpoint)
    if not ckpt_path.is_file():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)
    logger.info(f"Loading checkpoint: {ckpt_path}")
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    state_dict = state.get("model", state)                       # support raw state dicts too
    # Strip DDP prefix
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}

    epoch = state.get("epoch")
    best_metric = state.get("best_metric")
    if epoch is not None:
        logger.info(f"Checkpoint epoch: {epoch}, best_metric: {best_metric}")

    # ----- Build model -----
    model_cfg = resolve_model_config(state, cfg.model)
    num_classes = infer_num_classes(state_dict)
    logger.info(
        f"Architecture: {model_cfg['name']} "
        f"(feature_dim={model_cfg.get('feature_dim')}, "
        f"use_ibn={model_cfg.get('use_ibn', False)}, num_classes={num_classes})"
    )

    device = torch.device(str(cfg.device))
    model = build_reid_model(model_cfg, num_classes=num_classes).to(device)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning(f"Missing keys when loading state dict: {missing}")
    if unexpected:
        logger.warning(f"Unexpected keys when loading state dict: {unexpected}")
    model.eval()

    wrapper = ReIDExportWrapper(model, l2_normalize=cfg.export.l2_normalize).to(device)
    wrapper.eval()

    # ----- Trace to ONNX -----
    h, w, c = cfg.input.height, cfg.input.width, cfg.input.channels
    dummy_input = torch.randn(1, c, h, w, device=device)
    logger.info(f"Tracing with dummy input shape (1, {c}, {h}, {w}) on {device}")

    dynamic_axes = None
    if cfg.export.dynamic_batch:
        dynamic_axes = {
            "input":    {0: "batch_size"},
            "features": {0: "batch_size"},
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Exporting to {output_path}")
    torch.onnx.export(
        wrapper,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=cfg.export.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["features"],
        dynamic_axes=dynamic_axes,
    )
    raw_size_mb = output_path.stat().st_size / 1e6
    logger.success(f"Exported raw ONNX: {output_path.name} ({raw_size_mb:.2f} MB)")

    # ----- Simplify -----
    if cfg.export.simplify:
        logger.info("Simplifying with onnxsim ...")
        try:
            simplify_onnx(output_path)
            simp_size_mb = output_path.stat().st_size / 1e6
            logger.success(
                f"Simplified ONNX: {simp_size_mb:.2f} MB "
                f"(was {raw_size_mb:.2f} MB, -{(1 - simp_size_mb / raw_size_mb) * 100:.1f}%)"
            )
        except Exception as exc:                                # pragma: no cover
            logger.warning(f"onnxsim failed ({exc}); keeping the un-simplified file")

    # ----- Embed metadata -----
    feature_dim = int(model_cfg.get("feature_dim", 512))
    write_metadata(output_path, {
        "model_name": model_cfg["name"],
        "input_height": str(h),
        "input_width": str(w),
        "feature_dim": str(feature_dim),
        "l2_normalized": "true" if cfg.export.l2_normalize else "false",
        "trained_epoch": str(epoch) if epoch is not None else "unknown",
        "trained_best_metric": f"{best_metric:.6f}" if isinstance(best_metric, (int, float)) else "unknown",
        "exported_by": "deepsort.reid.entrypoints.export",
        "opset": str(cfg.export.opset),
    })
    logger.info("Embedded model metadata into ONNX")

    # ----- Numerical check -----
    if cfg.export.verify:
        logger.info("Verifying numerical agreement between PyTorch and ONNX ...")
        verify_numerical(
            wrapper,
            output_path,
            shape=(cfg.export.verify_batch_size, c, h, w),
            tolerance=cfg.export.verify_tolerance,
            device=device,
        )

    logger.success("=" * 70)
    logger.success(f"Export complete: {output_path.resolve()}")
    logger.success("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("Export interrupted by user (Ctrl-C)")
        sys.exit(130)
