"""Comprehensive Re-ID model evaluation with educational reporting.

------------------------------------------------------------------------
Theoretical background
------------------------------------------------------------------------
Re-identification evaluation under the Market-1501 protocol:

    1. Extract embeddings for a set of QUERY images and a (typically
       larger) set of GALLERY images.

    2. For each query, rank gallery items by ascending distance to the
       query embedding. Cosine distance is the de facto standard for
       L2-normalized features.

    3. Compute two complementary metrics:

       a) CMC (Cumulative Matching Characteristics) at various ranks.
          CMC@k answers: "Is at least one correct match in the top-k?"
          This is the intuitive accuracy metric (Rank-1, Rank-5, ...).

       b) mAP (mean Average Precision).
          For each query, AP integrates precision over EVERY correct
          match in the gallery, weighted by recall. mAP averages this
          across queries. Crucial when a query has multiple correct
          matches (the typical case).

       Why we need both: a model can have high Rank-1 (the closest match
       is right) yet low mAP (other correct matches are buried). High
       mAP requires the model to consistently bring ALL correct matches
       near the top — a much stronger property.

    4. Additional diagnostics:

       - DISTANCE DISTRIBUTION: positive (same identity) vs negative
         (different identity) pair distances. The bigger the gap, the
         better the model has separated identities in feature space.

       - PER-QUERY AP: lets us identify "hard" queries (camera angle,
         lighting, occlusion) where the model struggles.

       - PER-IDENTITY AP: lets us identify identities that are easy or
         hard to track. Hard identities often share appearance with
         many others (similar clothing).

       - PCA OF EMBEDDINGS: a qualitative 2D projection of the feature
         space. Tight clusters per identity = good representation.

------------------------------------------------------------------------
Usage
------------------------------------------------------------------------
    python -m deepsort.reid.entrypoints.evaluate -c configs/eval.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from loguru import logger
from torch.utils.data import DataLoader

from deepsort.reid.augmentations import build_eval_transforms
from deepsort.reid.entrypoints.utils import (
    load_config,
    log_config,
    namespace_to_dict,
    setup_training_logger,
)
from deepsort.reid.metrics import compute_distance_matrix, extract_features
from deepsort.reid.models import osnet as osnet_module
from deepsort.reid.utils import (
    build_query_gallery_from_paths,
    get_device,
    make_train_val_split,
    set_seed,
)

# =============================================================================
# Educational content
# =============================================================================
# These strings are emitted in the logs AND embedded into the summary.txt
# so that an end-user reading the report understands what every metric
# represents.

METRIC_EXPLANATIONS: Dict[str, str] = {
    "mAP": (
        "Mean Average Precision. For each query, we compute AP which "
        "integrates precision over ALL correct gallery matches, weighted "
        "by their rank. mAP is the average of AP across queries. "
        "Range [0, 1]. mAP > 0.6 is good; > 0.75 is excellent. "
        "It is THE gold-standard Re-ID metric because it captures "
        "ranking quality, not just top-1 success."
    ),
    "rank_1": (
        "Rank-1 accuracy. Fraction of queries whose closest gallery "
        "match (rank 1) has the correct identity. Most intuitive metric. "
        "High Rank-1 with low mAP means 'top match is good but others "
        "are buried' — typical sign of insufficient training."
    ),
    "rank_5": (
        "Rank-5 accuracy. Fraction of queries with a correct match "
        "anywhere in the top 5. Useful as an upper bound: if Rank-5 is "
        "much higher than Rank-1, the model 'knows' the answer but "
        "hesitates between similar identities."
    ),
    "rank_10": (
        "Rank-10 accuracy. Similar to Rank-5 but more lenient. In "
        "production tracking, Rank-10 is often the practical envelope: "
        "if the right identity is in the top-10, a downstream filter "
        "(motion, IoU) can disambiguate."
    ),
    "distance_gap": (
        "Mean distance between same-identity pairs minus mean distance "
        "between different-identity pairs (in absolute value). Bigger "
        "gap = better separation in feature space. Gap > 0.3 is good; "
        "> 0.5 is excellent for cosine distance."
    ),
}


def _interpret_metric(name: str, value: float) -> str:
    """Produce a short human-readable verdict for a metric value."""
    if name in ("mAP", "rank_1"):
        if value >= 0.75:
            return "excellent"
        if value >= 0.60:
            return "good"
        if value >= 0.40:
            return "fair"
        return "needs improvement"
    if name in ("rank_5", "rank_10"):
        if value >= 0.95:
            return "excellent"
        if value >= 0.85:
            return "good"
        return "fair"
    if name == "distance_gap":
        if value >= 0.5:
            return "excellent separation"
        if value >= 0.3:
            return "good separation"
        if value >= 0.15:
            return "moderate separation"
        return "weak separation"
    return ""


# =============================================================================
# Model building (mirrors train.py)
# =============================================================================


def resolve_model_config(state: Dict[str, Any], fallback) -> Dict[str, Any]:
    embedded = state.get("config")
    if isinstance(embedded, dict) and isinstance(embedded.get("model"), dict):
        return embedded["model"]
    return namespace_to_dict(fallback)


def build_model(model_cfg: Dict[str, Any], num_classes: int) -> torch.nn.Module:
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


# =============================================================================
# Detailed metric computation (per-query + per-identity)
# =============================================================================


def compute_detailed_metrics(
    distmat: np.ndarray,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
    max_rank: int = 50,
    q_camids: Optional[np.ndarray] = None,
    g_camids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute CMC + mAP and return per-query diagnostics.

    When both ``q_camids`` and ``g_camids`` are provided, the Market-1501
    cross-camera junk filter is applied: for each query, gallery items that
    share BOTH the query's identity AND its camera are removed before ranking
    (they are trivially-easy same-camera near-duplicates). This is what makes
    the reported mAP reflect true cross-camera re-identification.

    Returns a dict containing:
        - cmc                : (max_rank,) cumulative matching curve
        - mAP                : scalar
        - per_query          : list of dicts, one per VALID query
        - per_query_indices  : list of query indices that were valid
        - indices            : (Q, G) ranking by ascending distance (unfiltered)
        - matches            : (Q, G) 0/1 array marking correct matches in the
                               unfiltered ranking (used for visualization)
        - num_valid_queries  : int

    The per-query dict carries:
        q_idx, q_pid, AP, first_correct_rank, num_relevant
    """
    q_pids = np.asarray(q_pids, dtype=np.int64)
    g_pids = np.asarray(g_pids, dtype=np.int64)
    num_q, num_g = distmat.shape
    max_rank = min(max_rank, num_g)

    use_cam = q_camids is not None and g_camids is not None
    if use_cam:
        q_camids = np.asarray(q_camids, dtype=np.int64)
        g_camids = np.asarray(g_camids, dtype=np.int64)

    # Step 1: rank gallery for each query by ascending distance
    indices = np.argsort(distmat, axis=1)
    # Step 2: mark correct matches along that ranking (per-query, per-rank).
    # This unfiltered ``matches`` is kept for the retrieval visualization.
    matches = (g_pids[indices] == q_pids[:, None]).astype(np.int32)

    all_cmc: List[np.ndarray] = []
    all_AP: List[float] = []
    per_query_info: List[Dict[str, Any]] = []
    valid_query_indices: List[int] = []

    for q_idx in range(num_q):
        order = indices[q_idx]
        if use_cam:
            # Drop same-identity AND same-camera gallery items for this query.
            remove = (g_pids[order] == q_pids[q_idx]) & (
                g_camids[order] == q_camids[q_idx]
            )
            keep = ~remove
            ranked_matches = matches[q_idx][keep]
        else:
            ranked_matches = matches[q_idx]
        num_rel = int(ranked_matches.sum())
        if num_rel == 0:
            # No correct match in the gallery — skip (this happens if
            # the dataset is too small / split is degenerate).
            continue

        # CMC: cumulative count of correct matches, clipped to 1
        cmc = ranked_matches.cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank].astype(np.float32))

        # AP: sum_{k where match at k} precision_at_k  /  num_relevant
        ranks = np.arange(1, len(ranked_matches) + 1, dtype=np.float32)
        cum_match = ranked_matches.cumsum().astype(np.float32)
        precision_at_k = cum_match / ranks
        ap = float((precision_at_k * ranked_matches).sum() / num_rel)
        all_AP.append(ap)

        # Rank at which the FIRST correct match appears (1-indexed)
        first_rank = int(np.argmax(ranked_matches) + 1)

        per_query_info.append(
            {
                "q_idx": q_idx,
                "q_pid": int(q_pids[q_idx]),
                "AP": ap,
                "first_correct_rank": first_rank,
                "num_relevant": num_rel,
            }
        )
        valid_query_indices.append(q_idx)

    if not all_cmc:
        return {
            "cmc": np.zeros(max_rank, dtype=np.float32),
            "mAP": 0.0,
            "per_query": [],
            "per_query_indices": [],
            "indices": indices,
            "matches": matches,
            "num_valid_queries": 0,
        }

    return {
        "cmc": np.stack(all_cmc, axis=0).mean(axis=0),
        "mAP": float(np.mean(all_AP)),
        "per_query": per_query_info,
        "per_query_indices": valid_query_indices,
        "indices": indices,
        "matches": matches,
        "num_valid_queries": len(per_query_info),
    }


def compute_distance_distributions(
    distmat: np.ndarray,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
    max_samples: int = 50_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample positive (same-id) and negative (diff-id) pair distances.

    The full Q×G matrix can be huge, so we subsample uniformly. The
    means we report later are still representative.
    """
    same = g_pids[None, :] == q_pids[:, None]
    pos_d = distmat[same]
    neg_d = distmat[~same]
    if len(pos_d) > max_samples:
        pos_d = np.random.default_rng(0).choice(pos_d, size=max_samples, replace=False)
    if len(neg_d) > max_samples:
        neg_d = np.random.default_rng(1).choice(neg_d, size=max_samples, replace=False)
    return pos_d, neg_d


# =============================================================================
# Plotting
# =============================================================================


def plot_cmc_curve(
    cmc: np.ndarray, ranks_highlight: Sequence[int], output: Path
) -> None:
    """The classic Re-ID plot: rank on x-axis, accuracy on y-axis."""
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(1, len(cmc) + 1)
    ax.plot(x, cmc, color="tab:blue", linewidth=2)
    ax.fill_between(x, 0, cmc, color="tab:blue", alpha=0.15)
    for r in ranks_highlight:
        if r <= len(cmc):
            v = cmc[r - 1]
            ax.scatter([r], [v], color="tab:red", s=60, zorder=5)
            ax.annotate(
                f"R-{r}: {v:.3f}",
                xy=(r, v),
                xytext=(r + 0.5, v - 0.05),
                fontsize=10,
                color="tab:red",
            )
    ax.set_xlabel("Rank")
    ax.set_ylabel("Cumulative matching accuracy")
    ax.set_title("CMC curve — how often a correct match is in the top-K")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_ap_histogram(per_query_aps: np.ndarray, mAP: float, output: Path) -> None:
    """Distribution of per-query AP; spotting hard queries quickly."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(per_query_aps, bins=30, color="tab:green", alpha=0.7, edgecolor="white")
    ax.axvline(
        mAP,
        color="tab:red",
        linestyle="--",
        linewidth=2,
        label=f"mean (mAP) = {mAP:.3f}",
    )
    ax.axvline(
        np.median(per_query_aps),
        color="tab:orange",
        linestyle="--",
        linewidth=2,
        label=f"median = {np.median(per_query_aps):.3f}",
    )
    ax.set_xlabel("Average Precision (per query)")
    ax.set_ylabel("Number of queries")
    ax.set_title("Per-query AP distribution — left tail = hard queries")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_distance_distributions(
    pos_d: np.ndarray, neg_d: np.ndarray, output: Path
) -> None:
    """Positive vs negative pair distances — the visual sanity check.

    Two well-separated histograms = the model has learned identity-
    discriminative features. Overlap = ambiguity, room for improvement.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.linspace(min(pos_d.min(), neg_d.min()), max(pos_d.max(), neg_d.max()), 60)
    ax.hist(
        pos_d,
        bins=bins,
        alpha=0.6,
        label=f"Same identity (μ={pos_d.mean():.3f})",
        color="tab:green",
        edgecolor="white",
    )
    ax.hist(
        neg_d,
        bins=bins,
        alpha=0.6,
        label=f"Different identity (μ={neg_d.mean():.3f})",
        color="tab:red",
        edgecolor="white",
    )
    gap = neg_d.mean() - pos_d.mean()
    ax.set_xlabel("Cosine distance")
    ax.set_ylabel("Pair count")
    ax.set_title(f"Pair distance separability — gap = {gap:.3f}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_per_identity_ap(
    per_id_df: pd.DataFrame, output: Path, top_n: int = 30
) -> None:
    """Bar chart of average AP per identity, sorted ascending (hardest first)."""
    df = per_id_df.sort_values("mean_AP").head(top_n)
    fig, ax = plt.subplots(figsize=(12, max(6, len(df) * 0.25)))
    bars = ax.barh(
        df["identity_name"], df["mean_AP"], color=plt.cm.RdYlGn(df["mean_AP"].values)
    )
    ax.set_xlabel("Mean AP")
    ax.set_title(f"Hardest {top_n} identities (lowest AP)")
    ax.set_xlim(0, 1)
    ax.grid(True, axis="x", alpha=0.3)
    for bar, val in zip(bars, df["mean_AP"]):
        ax.text(
            val + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va="center",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_pca_embeddings(
    features: np.ndarray,
    pids: np.ndarray,
    label_to_name: Dict[int, str],
    output: Path,
    num_identities: int = 15,
    seed: int = 42,
) -> None:
    """2D PCA projection of features, colored by identity.

    Why PCA and not t-SNE: PCA is deterministic, fast, and free of
    sklearn (which isn't in our deps). It captures the *linear*
    structure of the feature space, which is what BNNeck + L2 + cosine
    optimization explicitly targets — so PCA is actually well-aligned
    with the geometry we care about.
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(pids)
    if len(unique) > num_identities:
        unique = rng.choice(unique, size=num_identities, replace=False)
    mask = np.isin(pids, unique)
    X = features[mask]
    y = pids[mask]

    # PCA via SVD
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ Vt[:2].T

    fig, ax = plt.subplots(figsize=(11, 8))
    cmap = plt.cm.tab20
    for i, pid in enumerate(unique):
        m = y == pid
        ax.scatter(
            proj[m, 0],
            proj[m, 1],
            color=cmap(i % cmap.N),
            s=40,
            alpha=0.7,
            label=label_to_name.get(int(pid), str(pid)),
            edgecolors="white",
            linewidths=0.5,
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Feature space (PCA 2D) — {len(unique)} identities subsampled")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_retrieval_examples(
    query_paths: List[Path],
    gallery_paths_per_query: List[List[Path]],
    correctness_per_query: List[List[bool]],
    output: Path,
) -> None:
    """Visual grid of (query, top-K gallery) with green/red borders."""
    n_q = len(query_paths)
    k = len(gallery_paths_per_query[0]) if gallery_paths_per_query else 0
    fig, axes = plt.subplots(n_q, k + 1, figsize=(2.2 * (k + 1), 3 * n_q))
    if n_q == 1:
        axes = axes[None, :]

    for r in range(n_q):
        # Query
        ax = axes[r, 0]
        img = cv2.imread(str(query_paths[r]))
        if img is not None:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title("Query", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("black")
            spine.set_linewidth(1.5)

        # Top-K gallery
        for c in range(k):
            ax = axes[r, c + 1]
            img = cv2.imread(str(gallery_paths_per_query[r][c]))
            if img is not None:
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ok = correctness_per_query[r][c]
            ax.set_title(
                f"R-{c + 1} {'✓' if ok else '✗'}",
                fontsize=10,
                color="green" if ok else "red",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            color = "green" if ok else "red"
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(3)

    fig.suptitle("Retrieval examples — green = correct, red = wrong", fontsize=12)
    fig.tight_layout()
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Summary report generation
# =============================================================================


def write_summary_report(
    summary_path: Path,
    ckpt_path: Path,
    state: Dict[str, Any],
    cfg,
    n_query: int,
    n_gallery: int,
    n_valid: int,
    mAP: float,
    cmc: np.ndarray,
    ranks: Sequence[int],
    pos_d_mean: float,
    neg_d_mean: float,
    hardest: pd.DataFrame,
    easiest: pd.DataFrame,
) -> None:
    """Generate a human-readable summary with interpretations."""
    gap = float(abs(neg_d_mean - pos_d_mean))
    rank1 = float(cmc[0])

    # Build recommendations based on the actual numbers
    recs: List[str] = []
    if mAP < 0.4:
        recs.append(
            "- mAP is low: consider more training epochs, a larger model, "
            "or more identities in the train set."
        )
    if mAP < 0.6 and rank1 > 0.8:
        recs.append(
            "- Rank-1 is high but mAP is moderate: the model finds 'a' "
            "correct match but ranks 'all' correct matches inconsistently. "
            "Train longer; consider stronger triplet mining (larger P, K)."
        )
    if gap < 0.3:
        recs.append(
            "- Distance gap is small: the feature space is not well "
            "separated. Increase triplet weight, train longer, or check "
            "data quality (mislabeled identities, low resolution)."
        )
    if not recs:
        recs.append(
            "- Numbers look healthy. Consider exporting to ONNX and "
            "deploying for tracking benchmarks."
        )

    lines: List[str] = []
    add = lines.append
    bar = "=" * 70

    add(bar)
    add("Re-ID Model Evaluation Summary")
    add(bar)
    add(f"Checkpoint     : {ckpt_path}")
    add(f"Trained epoch  : {state.get('epoch', 'unknown')}")
    add(f"Trained best   : {state.get('best_metric', 'unknown')}")
    add(f"Eval date      : {dt.datetime.now().isoformat(timespec='seconds')}")
    add(f"Dataset root   : {cfg.data.root}")
    add(f"Query images   : {n_query}")
    add(f"Gallery images : {n_gallery}")
    add(f"Valid queries  : {n_valid}  (queries with at least one match in gallery)")
    add(f"Metric         : {cfg.evaluation.metric}")
    add("")
    add(bar)
    add("KEY METRICS")
    add(bar)
    add(f"mAP            : {mAP:.4f}   ({_interpret_metric('mAP', mAP)})")
    for r in ranks:
        if r <= len(cmc):
            v = float(cmc[r - 1])
            add(f"Rank-{r:<2}        : {v:.4f}   ({_interpret_metric(f'rank_{r}', v)})")
    add("")
    add(bar)
    add("SEPARABILITY")
    add(bar)
    add(f"Same-id distance mean      : {pos_d_mean:.4f}")
    add(f"Different-id distance mean : {neg_d_mean:.4f}")
    add(
        f"Gap                        : {gap:.4f}   ({_interpret_metric('distance_gap', gap)})"
    )
    add("")
    add(bar)
    add("WHAT EACH METRIC MEANS")
    add(bar)
    add("mAP       — " + METRIC_EXPLANATIONS["mAP"])
    add("")
    add("Rank-1    — " + METRIC_EXPLANATIONS["rank_1"])
    add("")
    add("Rank-5/10 — " + METRIC_EXPLANATIONS["rank_5"])
    add("")
    add("Gap       — " + METRIC_EXPLANATIONS["distance_gap"])
    add("")
    add(bar)
    add("HARDEST QUERIES (lowest AP)")
    add(bar)
    add(hardest.to_string(index=False))
    add("")
    add(bar)
    add("EASIEST QUERIES (highest AP)")
    add(bar)
    add(easiest.to_string(index=False))
    add("")
    add(bar)
    add("RECOMMENDATIONS")
    add(bar)
    for r in recs:
        add(r)
    add("")
    add(bar)
    add("END OF REPORT")
    add(bar)

    summary_path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Comprehensive Re-ID evaluation")
    parser.add_argument("--config", "-c", required=True, help="Path to eval.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # -------- Build unique output folder --------
    ckpt_path = Path(cfg.checkpoint)
    exp_name = cfg.experiment_name or ckpt_path.stem
    if cfg.include_timestamp:
        stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        exp_name = f"{exp_name}_{stamp}"

    base_output = Path(cfg.output_dir) / exp_name
    csv_dir = base_output / "csv"
    plots_dir = base_output / "plots"
    logs_dir = base_output / "logs"
    for d in (csv_dir, plots_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    setup_training_logger(base_output, debug=False)
    logger.info("=" * 70)
    logger.info("Re-ID model evaluation")
    logger.info("=" * 70)
    logger.info(f"Output directory: {base_output.resolve()}")
    log_config(cfg)

    # Snapshot the config used (reproducibility)
    shutil.copyfile(args.config, base_output / "eval_config.yaml")

    # -------- Reproducibility & device --------
    set_seed(cfg.evaluation.seed)
    device = (
        get_device() if str(cfg.device).lower() == "auto" else torch.device(cfg.device)
    )
    logger.info(f"Device: {device}")

    # -------- Load checkpoint --------
    if not ckpt_path.is_file():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)
    logger.info(f"Loading checkpoint: {ckpt_path}")
    state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    sd = state.get("model", state)
    if any(k.startswith("module.") for k in sd):
        sd = {k.removeprefix("module."): v for k, v in sd.items()}

    # -------- Build query and gallery dataloaders --------
    # Two modes:
    #   1) EXPLICIT  : data.query_root and data.gallery_root are both set.
    #                  Standard Re-ID protocol (Market-1501, DukeMTMC-reID).
    #   2) AUTO-SPLIT: fall back to make_train_val_split, which carves a
    #                  query/gallery out of a single test directory using
    #                  the same seed and val_ratio as training.
    eval_tf = build_eval_transforms(height=cfg.data.height, width=cfg.data.width)

    query_root = getattr(cfg.data, "query_root", None)
    gallery_root = getattr(cfg.data, "gallery_root", None)

    if query_root and gallery_root:
        logger.info("Evaluation mode: EXPLICIT (separate query_root + gallery_root)")
        logger.info(f"  query_root   : {query_root}")
        logger.info(f"  gallery_root : {gallery_root}")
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
        query_subset, gallery_subset = build_query_gallery_from_paths(
            query_root=query_root,
            gallery_root=gallery_root,
            transform=eval_tf,
            min_samples_per_id=int(getattr(cfg.data, "min_samples_per_id_val", 1)),
            **scan_kwargs,
        )
    else:
        if query_root or gallery_root:
            logger.warning(
                "Only one of query_root/gallery_root was provided. Both are "
                "required for EXPLICIT mode — falling back to AUTO-SPLIT."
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
        logger.info("Evaluation mode: AUTO-SPLIT (val carved from a single root)")
        train_set, query_subset, gallery_subset = make_train_val_split(
            root=cfg.data.root,
            val_ratio=cfg.data.val_ratio,
            num_query_per_id=cfg.data.num_query_per_id,
            transform_train=eval_tf,
            transform_eval=eval_tf,
            min_samples_per_id_train=cfg.data.min_samples_per_id_train,
            min_samples_per_id_val=cfg.data.min_samples_per_id_val,
            seed=cfg.evaluation.seed,
            **scan_kwargs,
        )
        del train_set  # not needed for evaluation

    # In both modes, query_subset and gallery_subset are torch.utils.data.Subset
    # instances. The label mapping is consistent between them because:
    #   - AUTO-SPLIT: both subsets share the same underlying ReIDDataset.
    #   - EXPLICIT  : both ReIDDataset instances were built with the same
    #                 id_to_label_map (see build_query_gallery_from_paths).
    query_dataset = query_subset.dataset
    gallery_dataset = gallery_subset.dataset
    label_to_name = query_dataset.label_to_id  # works for both modes

    # Build model with the right num_classes (read from checkpoint)
    model_cfg = resolve_model_config(state, cfg.model)
    classifier_w = sd.get("classifier.weight")
    num_classes = int(classifier_w.shape[0]) if classifier_w is not None else 2
    model = build_model(model_cfg, num_classes=num_classes).to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        logger.warning(f"Missing keys: {missing}")
    if unexpected:
        logger.warning(f"Unexpected keys: {unexpected}")

    logger.info(
        f"Architecture   : {model_cfg['name']} "
        f"(feature_dim={model_cfg.get('feature_dim')})"
    )
    logger.info(f"Query images   : {len(query_subset)}")
    logger.info(f"Gallery images : {len(gallery_subset)}")

    nw = cfg.data.num_workers
    query_loader = DataLoader(
        query_subset, batch_size=cfg.data.batch_size, shuffle=False, num_workers=nw
    )
    gallery_loader = DataLoader(
        gallery_subset, batch_size=cfg.data.batch_size, shuffle=False, num_workers=nw
    )

    # -------- Educational log: feature extraction --------
    logger.info("─" * 70)
    logger.info("Extracting features ... (1/4)")
    logger.info(
        "Why: the Re-ID model maps each image to a fixed-size embedding "
        "vector. Similar people → similar embeddings."
    )
    q_feats, q_pids, q_camids = extract_features(
        model,
        query_loader,
        device=device,
        use_tta=cfg.evaluation.use_tta,
        desc="Query features",
    )
    g_feats, g_pids, g_camids = extract_features(
        model,
        gallery_loader,
        device=device,
        use_tta=cfg.evaluation.use_tta,
        desc="Gallery features",
    )
    logger.info(f"Query features  : {tuple(q_feats.shape)}")
    logger.info(f"Gallery features: {tuple(g_feats.shape)}")
    logger.info("Features are L2-normalized → cosine distance = 1 − dot product.")

    # -------- Distance matrix --------
    logger.info("─" * 70)
    logger.info("Computing pairwise distance matrix ... (2/4)")
    logger.info(
        "Why: a (Q × G) matrix of distances lets us rank gallery items "
        "from closest to farthest for each query."
    )
    distmat_t = compute_distance_matrix(q_feats, g_feats, metric=cfg.evaluation.metric)
    distmat = distmat_t.cpu().numpy()
    q_pids_np = q_pids.numpy()
    g_pids_np = g_pids.numpy()
    q_camids_np = q_camids.numpy()
    g_camids_np = g_camids.numpy()
    # Apply the cross-camera junk filter only when real camera ids are present
    # (canonical filenames). Otherwise fall back to the no-camera protocol.
    use_cam = bool((q_camids_np >= 0).any() and (g_camids_np >= 0).any())
    if use_cam:
        logger.info(
            "Camera ids detected → applying Market-1501 cross-camera junk "
            "filter (same-id + same-camera gallery items removed per query)."
        )
    else:
        logger.warning(
            "No camera ids found in filenames → evaluating WITHOUT cross-camera "
            "filtering (metrics will be optimistic). Use the reorganized "
            "dataset with canonical _c<cam>_ filenames for a faithful protocol."
        )
    logger.info(f"Distance matrix : {distmat.shape}  (smaller = more similar)")

    # -------- Metrics --------
    logger.info("─" * 70)
    logger.info("Computing CMC + mAP ... (3/4)")
    logger.info(
        "Protocol: Market-1501 (Zheng et al., ICCV 2015). "
        "For each query, rank gallery by distance, then compute:"
    )
    logger.info("  · CMC@k : has at least one correct match appeared in top-k?")
    logger.info("  · AP    : average precision over ALL correct matches.")
    results = compute_detailed_metrics(
        distmat,
        q_pids_np,
        g_pids_np,
        max_rank=cfg.evaluation.max_rank,
        q_camids=q_camids_np if use_cam else None,
        g_camids=g_camids_np if use_cam else None,
    )
    mAP = results["mAP"]
    cmc = results["cmc"]
    per_query_info = results["per_query"]
    n_valid = results["num_valid_queries"]

    logger.info("─" * 70)
    logger.info("RESULTS")
    logger.info(f"  mAP        = {mAP:.4f}   ({_interpret_metric('mAP', mAP)})")
    for r in cfg.evaluation.ranks:
        if r <= len(cmc):
            v = float(cmc[r - 1])
            logger.info(
                f"  Rank-{r:<3}   = {v:.4f}   ({_interpret_metric(f'rank_{r}', v)})"
            )

    # Distance separability diagnostic
    pos_d, neg_d = compute_distance_distributions(distmat, q_pids_np, g_pids_np)
    pos_mean, neg_mean = float(pos_d.mean()), float(neg_d.mean())
    gap = float(abs(neg_mean - pos_mean))
    logger.info(
        f"  Distance gap = {gap:.4f}   ({_interpret_metric('distance_gap', gap)})"
    )

    # -------- CSVs --------
    logger.info("─" * 70)
    logger.info("Saving CSV outputs ... (4/4)")
    save_csv = bool(getattr(cfg.reports, "save_csv", True))
    if save_csv:
        # Summary table
        rank_rows = []
        for r in cfg.evaluation.ranks:
            if r <= len(cmc):
                rank_rows.append({"metric": f"Rank-{r}", "value": float(cmc[r - 1])})
        summary_df = pd.DataFrame(
            [{"metric": "mAP", "value": mAP}]
            + rank_rows
            + [
                {"metric": "distance_gap", "value": gap},
                {"metric": "num_valid_queries", "value": n_valid},
            ]
        )
        summary_df.to_csv(csv_dir / "summary_metrics.csv", index=False)

        # Per-query
        per_query_df = pd.DataFrame(per_query_info)
        per_query_df["identity_name"] = per_query_df["q_pid"].map(
            lambda p: label_to_name.get(int(p), str(p))
        )
        per_query_df = per_query_df[
            [
                "q_idx",
                "q_pid",
                "identity_name",
                "AP",
                "first_correct_rank",
                "num_relevant",
            ]
        ]
        per_query_df.to_csv(csv_dir / "per_query_ap.csv", index=False)

        # Per-identity aggregation
        per_id_df = (
            per_query_df.groupby(["q_pid", "identity_name"])
            .agg(
                mean_AP=("AP", "mean"),
                std_AP=("AP", "std"),
                n_queries=("AP", "count"),
                median_first_rank=("first_correct_rank", "median"),
            )
            .reset_index()
            .sort_values("mean_AP")
        )
        per_id_df["std_AP"] = per_id_df["std_AP"].fillna(0.0)
        per_id_df.to_csv(csv_dir / "per_identity_ap.csv", index=False)

        # CMC
        cmc_df = pd.DataFrame({"rank": np.arange(1, len(cmc) + 1), "accuracy": cmc})
        cmc_df.to_csv(csv_dir / "cmc_curve.csv", index=False)

        # Top-K retrievals
        K = int(cfg.reports.top_k_for_viz)
        top_k_rows = []
        for q_idx in range(distmat.shape[0]):
            order = results["indices"][q_idx]
            for k in range(min(K, len(order))):
                g_idx = int(order[k])
                top_k_rows.append(
                    {
                        "query_idx": q_idx,
                        "query_pid": int(q_pids_np[q_idx]),
                        "query_identity": label_to_name.get(
                            int(q_pids_np[q_idx]), str(q_pids_np[q_idx])
                        ),
                        "rank": k + 1,
                        "gallery_idx": g_idx,
                        "gallery_pid": int(g_pids_np[g_idx]),
                        "distance": float(distmat[q_idx, g_idx]),
                        "is_correct": bool(q_pids_np[q_idx] == g_pids_np[g_idx]),
                    }
                )
        pd.DataFrame(top_k_rows).to_csv(csv_dir / "top_k_retrievals.csv", index=False)

        logger.info(f"  CSVs written to: {csv_dir}")

    # -------- Plots --------
    if bool(getattr(cfg.reports, "save_plots", True)):
        plot_cmc_curve(cmc, cfg.evaluation.ranks, plots_dir / "cmc_curve.png")
        plot_ap_histogram(
            np.array([p["AP"] for p in per_query_info]),
            mAP,
            plots_dir / "per_query_ap_histogram.png",
        )
        plot_distance_distributions(
            pos_d, neg_d, plots_dir / "distance_distributions.png"
        )

        if save_csv:
            plot_per_identity_ap(per_id_df, plots_dir / "per_identity_ap.png")

        if bool(getattr(cfg.reports, "embeddings_visualization", True)):
            all_feats = torch.cat([q_feats, g_feats], dim=0).numpy()
            all_pids = np.concatenate([q_pids_np, g_pids_np])
            plot_pca_embeddings(
                all_feats,
                all_pids,
                label_to_name,
                plots_dir / "embeddings_pca.png",
                num_identities=cfg.reports.num_identities_for_viz,
                seed=cfg.evaluation.seed,
            )

        # Retrieval examples grid
        if bool(getattr(cfg.reports, "save_top_k_visualization", True)):
            try:
                n_examples = int(cfg.reports.num_query_examples_viz)
                K = int(cfg.reports.top_k_for_viz)
                # Pick a mix of easy and hard queries for the viz
                per_q_sorted = sorted(per_query_info, key=lambda d: d["AP"])
                pick = (
                    per_q_sorted[: n_examples // 2]
                    + per_q_sorted[-(n_examples - n_examples // 2) :]
                )

                q_paths, g_paths_list, ok_list = [], [], []
                for entry in pick:
                    q_idx = entry["q_idx"]
                    # Query path comes from the query dataset
                    q_global_idx = query_subset.indices[q_idx]
                    q_path, _ = query_dataset.samples[q_global_idx]
                    q_paths.append(Path(q_path))

                    # Gallery paths come from the gallery dataset (which
                    # may or may not be the same object as query_dataset)
                    order = results["indices"][q_idx][:K]
                    gp, ok = [], []
                    for g_idx in order:
                        g_global_idx = gallery_subset.indices[int(g_idx)]
                        gp.append(Path(gallery_dataset.samples[g_global_idx][0]))
                        ok.append(bool(q_pids_np[q_idx] == g_pids_np[int(g_idx)]))
                    g_paths_list.append(gp)
                    ok_list.append(ok)

                plot_retrieval_examples(
                    q_paths,
                    g_paths_list,
                    ok_list,
                    plots_dir / "retrieval_examples.png",
                )
            except Exception as exc:  # pragma: no cover
                logger.warning(f"Could not generate retrieval examples: {exc}")

        logger.info(f"  Plots written to: {plots_dir}")

    # -------- Summary report --------
    if save_csv:
        hardest_df = per_query_df.nsmallest(5, "AP")[
            ["identity_name", "AP", "first_correct_rank", "num_relevant"]
        ].round(4)
        easiest_df = per_query_df.nlargest(5, "AP")[
            ["identity_name", "AP", "first_correct_rank", "num_relevant"]
        ].round(4)
    else:
        hardest_df = pd.DataFrame()
        easiest_df = pd.DataFrame()

    write_summary_report(
        summary_path=base_output / "summary.txt",
        ckpt_path=ckpt_path,
        state=state,
        cfg=cfg,
        n_query=len(query_subset),
        n_gallery=len(gallery_subset),
        n_valid=n_valid,
        mAP=mAP,
        cmc=cmc,
        ranks=cfg.evaluation.ranks,
        pos_d_mean=pos_mean,
        neg_d_mean=neg_mean,
        hardest=hardest_df,
        easiest=easiest_df,
    )
    logger.info(f"  Summary report : {base_output / 'summary.txt'}")

    # Metric explanations as a separate doc
    (base_output / "metrics_explanation.md").write_text(
        "# Re-ID Evaluation Metrics — Explanations\n\n"
        + "\n\n".join(f"## {k}\n\n{v}" for k, v in METRIC_EXPLANATIONS.items()),
        encoding="utf-8",
    )

    logger.success("=" * 70)
    logger.success(f"Evaluation complete. Open {base_output / 'summary.txt'}")
    logger.success("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("Evaluation interrupted by user (Ctrl-C)")
        sys.exit(130)
