"""End-to-end sanity run for the Re-ID training pipeline (fast, CPU-friendly).

Exercises the whole chain on a small identity subset so it finishes in minutes:
  scan -> PK sampler -> triplet mining -> forward/backward -> camera-aware
  validation -> CMC/mAP metrics.

It is NOT a real training; it only checks that every stage is wired correctly,
that the triplet loss is actually active (the bug that caused the 40% plateau),
and that the camera junk filter is applied during validation.

Everything is driven by the SAME YAML config as real training: model variant,
feature_dim, pretrained_imagenet, batch_size, num_instances, num_threads, and
the dataset root are all read from the config — no environment variables.

Usage::

    python scripts/sanity_train.py --config human_reid/train.yaml
    python scripts/sanity_train.py --config human_reid/train.yaml --max-ids 120 --steps 60
"""
import argparse
import sys
import time
from pathlib import Path

import torch
from loguru import logger
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from deepsort.reid.augmentations import build_eval_transforms, build_train_transforms
from deepsort.reid.dataset import RandomIdentitySampler, ReIDDataset
from deepsort.reid.entrypoints.utils import load_config
from deepsort.reid.lossfn import ReIDLoss
from deepsort.reid.metrics import evaluate_features, extract_features
from deepsort.reid.models import osnet as osnet_module
from deepsort.reid.utils import split_query_gallery


def build_model_from_cfg(cfg, num_classes: int) -> torch.nn.Module:
    """Instantiate the OSNet variant declared in the config (sanity subset)."""
    builder = getattr(osnet_module, cfg.model.name)
    return builder(
        num_classes=num_classes,
        feature_dim=getattr(cfg.model, "feature_dim", 512),
        loss=getattr(cfg.model, "loss", "softmax_triplet"),
        use_ibn=getattr(cfg.model, "use_ibn", False),
        pretrained=getattr(cfg.model, "pretrained_imagenet", False),
        pretrained_cache=getattr(cfg.model, "pretrained_cache", None),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "-c", default="human_reid/train.yaml",
                        help="Training YAML (same one used for real training)")
    parser.add_argument("--max-ids", type=int, default=160,
                        help="Number of identities to sample for the sanity run")
    parser.add_argument("--steps", type=int, default=40,
                        help="Number of training steps to run")
    args = parser.parse_args()

    cfg = load_config(args.config)

    num_threads = getattr(cfg.training, "num_threads", None)
    if num_threads:
        torch.set_num_threads(int(num_threads))
    torch.manual_seed(getattr(cfg, "seed", 0))

    # The sanity subset is carved from the validation source (test_root if set,
    # else root) so it is small and fast to scan.
    source = getattr(cfg.data, "test_root", None) or cfg.data.root
    batch = int(cfg.training.batch_size)
    K = int(cfg.training.num_instances)
    P = batch // K

    logger.info("=" * 70)
    logger.info("Re-ID pipeline SANITY run (subset, not a real training)")
    logger.info("=" * 70)
    logger.info(f"Config:     {args.config}")
    logger.info(f"Source:     {source}")
    logger.info(f"Model:      {cfg.model.name} (feature_dim={cfg.model.feature_dim}, "
                f"pretrained_imagenet={getattr(cfg.model, 'pretrained_imagenet', False)})")
    logger.info(f"Batch:      {batch} = P{P} x K{K}  | threads={num_threads} | steps={args.steps}")

    # ---- Identity subset: those with enough samples and >=2 cameras ----
    eval_tf = build_eval_transforms(height=cfg.data.height, width=cfg.data.width)
    train_tf = build_train_transforms(height=cfg.data.height, width=cfg.data.width)

    probe = ReIDDataset(source, transform=eval_tf, min_samples_per_id=K,
                        return_camid=True, verbose_scan=False)
    # Keep identities that have at least 2 distinct cameras (so the cross-camera
    # filter has something to do) and order deterministically.
    cams_by_label: dict = {}
    for label, cam in zip(probe.labels, probe.camids):
        cams_by_label.setdefault(label, set()).add(cam)
    usable = [lab for lab, cams in cams_by_label.items() if len(cams) >= 2]
    usable = sorted(usable)[: args.max_ids]
    if len(usable) < P + 2:
        logger.error(f"Only {len(usable)} usable identities; need at least {P + 2}.")
        sys.exit(1)

    n_val = max(P, len(usable) // 3)
    val_labels = set(usable[:n_val])
    train_labels = set(usable[n_val:])
    name_for = {v: k for k, v in probe.id_to_label.items()}
    train_ids = [name_for[l] for l in train_labels]
    val_ids = [name_for[l] for l in val_labels]

    logger.info(f"Subset:     {len(train_ids)} train ids / {len(val_ids)} val ids "
                f"(filtered to multi-camera identities)")

    train_set = ReIDDataset(source, transform=train_tf, identities_subset=train_ids,
                            min_samples_per_id=K,
                            max_samples_per_id=getattr(cfg.data, "max_samples_per_id_train", None),
                            verbose_scan=False)
    val_set = ReIDDataset(source, transform=eval_tf, identities_subset=val_ids,
                          min_samples_per_id=2, return_camid=True, verbose_scan=False)
    query, gallery = split_query_gallery(val_set, num_query_per_id=1, seed=cfg.seed)
    logger.info(f"   train {len(train_set)} imgs / {train_set.num_identities} ids | "
                f"val query {len(query)} gallery {len(gallery)}")

    sampler = RandomIdentitySampler(train_set.labels, batch_size=batch,
                                    num_instances=K, seed=cfg.seed)
    nw = int(getattr(cfg.data, "num_workers", 2))
    loader = DataLoader(train_set, batch_size=batch, sampler=sampler,
                        num_workers=nw, drop_last=True)

    model = build_model_from_cfg(cfg, train_set.num_identities)
    crit = ReIDLoss(num_classes=train_set.num_identities, margin=cfg.loss.margin,
                    epsilon=cfg.loss.epsilon)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.optimizer.lr)

    # ---- Short training loop ----
    logger.info("-" * 70)
    logger.info(f"Training {args.steps} steps ...")
    model.train()
    it = iter(loader)
    t0 = time.time()
    first_active = last_active = None
    for step in range(args.steps):
        try:
            imgs, labels = next(it)
        except StopIteration:
            it = iter(loader)
            imgs, labels = next(it)
        logits, feats = model(imgs)
        loss, logs = crit(logits, feats, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if first_active is None:
            first_active = logs["active_triplets"]
        last_active = logs["active_triplets"]
        if step % 8 == 0 or step == args.steps - 1:
            logger.info(
                f"  step {step:3d}: loss={logs['loss']:.3f} ce={logs['loss_ce']:.3f} "
                f"tri={logs['loss_triplet']:.4f} active={logs['active_triplets']:.0%} "
                f"d_ap={logs.get('dist_ap_mean', 0):.2f} d_an={logs.get('dist_an_mean', 0):.2f}"
            )
    logger.info(f"   {(time.time() - t0) / args.steps:.2f}s/step")

    # ---- Camera-aware validation ----
    logger.info("-" * 70)
    logger.info("Camera-aware validation ...")
    ql = DataLoader(query, batch_size=32, num_workers=nw)
    gl = DataLoader(gallery, batch_size=32, num_workers=nw)
    qf, qp, qc = extract_features(model, ql, device="cpu", use_tta=False)
    gf, gp, gc = extract_features(model, gl, device="cpu", use_tta=False)
    use_cam = bool((qc >= 0).any() and (gc >= 0).any())
    res_cam = evaluate_features(qf, qp, gf, gp, query_camids=qc, gallery_camids=gc,
                                metric=cfg.validation.metric, ranks=(1, 5, 10))
    res_nocam = evaluate_features(qf, qp, gf, gp,
                                  metric=cfg.validation.metric, ranks=(1, 5, 10))
    logger.info(f"   extract_features returns camids (cross-camera filter active: {use_cam})")
    logger.info(f"   WITH cam filter : mAP={res_cam['mAP']:.3f} "
                f"rank1={res_cam.get('rank_1', 0):.3f} valid_q={res_cam['num_valid_query']}")
    logger.info(f"   WITHOUT filter  : mAP={res_nocam['mAP']:.3f} "
                f"rank1={res_nocam.get('rank_1', 0):.3f} valid_q={res_nocam['num_valid_query']}")

    # ---- Health checks ----
    logger.info("-" * 70)
    ok = True
    if last_active is None or last_active <= 0.01:
        logger.error("Triplet loss is INACTIVE (active_triplets ~ 0) — check PK batch.")
        ok = False
    else:
        logger.success(f"Triplet active ({first_active:.0%} -> {last_active:.0%}): "
                       "PK mining works.")
    if use_cam and res_cam["mAP"] <= res_nocam["mAP"]:
        logger.success("Camera filter lowers metrics as expected (removes easy "
                       "same-camera matches): evaluation is faithful.")
    elif not use_cam:
        logger.warning("No camera ids found — cross-camera filter not exercised.")
    logger.success("Sanity run complete." if ok else "Sanity run found issues (see above).")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
