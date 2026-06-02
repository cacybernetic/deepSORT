"""End-to-end sanity run for the Re-ID training pipeline (fast, CPU-friendly).

Exercises the whole chain on a small identity subset so it finishes in minutes:
  scan -> PK sampler -> triplet mining -> forward/backward -> camera-aware
  validation -> CMC/mAP metrics.

It is NOT a real training; it only checks that every stage is wired correctly,
that the triplet loss is actually active (the bug that caused the 40% plateau),
and that the camera junk filter is applied during validation.
"""
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from deepsort.reid.augmentations import build_eval_transforms, build_train_transforms
from deepsort.reid.dataset import RandomIdentitySampler, ReIDDataset
from deepsort.reid.lossfn import ReIDLoss
from deepsort.reid.metrics import evaluate_features, extract_features
from deepsort.reid.models.osnet import osnet_x0_25
from deepsort.reid.utils import split_query_gallery

torch.manual_seed(0)
torch.set_num_threads(2)

ROOT = "/home/mokira3d48/datasets/reid_dataset_merge_cam/test"
ids = Path("/tmp/sanity_ids.txt").read_text().split()
train_ids, val_ids = ids[:100], ids[100:160]
K, P = 4, 8
BATCH = P * K
N_STEPS = 40

print(f"== Building datasets (train={len(train_ids)} ids, val={len(val_ids)} ids) ==")
train_tf = build_train_transforms()
eval_tf = build_eval_transforms()
train_set = ReIDDataset(ROOT, transform=train_tf, identities_subset=train_ids,
                        min_samples_per_id=K, max_samples_per_id=12, verbose_scan=False)
val_set = ReIDDataset(ROOT, transform=eval_tf, identities_subset=val_ids,
                      min_samples_per_id=2, return_camid=True, verbose_scan=False)
query, gallery = split_query_gallery(val_set, num_query_per_id=1, seed=0)
print(f"   train {len(train_set)} imgs / {train_set.num_identities} ids | "
      f"val query {len(query)} gallery {len(gallery)}")

sampler = RandomIdentitySampler(train_set.labels, batch_size=BATCH, num_instances=K, seed=0)
loader = DataLoader(train_set, batch_size=BATCH, sampler=sampler, num_workers=2,
                    drop_last=True)

model = osnet_x0_25(num_classes=train_set.num_identities, feature_dim=128,
                    loss="softmax_triplet")
crit = ReIDLoss(num_classes=train_set.num_identities, margin=0.3, epsilon=0.1)
opt = torch.optim.Adam(model.parameters(), lr=3.5e-4)

print(f"\n== Training {N_STEPS} steps (batch {BATCH} = P{P}xK{K}) ==")
model.train()
it = iter(loader)
t0 = time.time()
for step in range(N_STEPS):
    try:
        imgs, labels = next(it)
    except StopIteration:
        it = iter(loader)
        imgs, labels = next(it)
    logits, feats = model(imgs)
    loss, logs = crit(logits, feats, labels)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 8 == 0 or step == N_STEPS - 1:
        print(f"  step {step:3d}: loss={logs['loss']:.3f} ce={logs['loss_ce']:.3f} "
              f"tri={logs['loss_triplet']:.4f} active={logs['active_triplets']:.0%} "
              f"d_ap={logs.get('dist_ap_mean', 0):.2f} d_an={logs.get('dist_an_mean', 0):.2f}")
print(f"   { (time.time()-t0)/N_STEPS:.2f}s/step")

print("\n== Camera-aware validation ==")
ql = DataLoader(query, batch_size=32, num_workers=2)
gl = DataLoader(gallery, batch_size=32, num_workers=2)
qf, qp, qc = extract_features(model, ql, device="cpu", use_tta=False)
gf, gp, gc = extract_features(model, gl, device="cpu", use_tta=False)
print(f"   extract_features returns camids: q_uniq={sorted(set(qc.tolist()))[:6]}...")
use_cam = bool((qc >= 0).any() and (gc >= 0).any())
res_cam = evaluate_features(qf, qp, gf, gp, query_camids=qc, gallery_camids=gc,
                            metric="cosine", ranks=(1, 5, 10))
res_nocam = evaluate_features(qf, qp, gf, gp, metric="cosine", ranks=(1, 5, 10))
print(f"   camera filter active: {use_cam}")
print(f"   WITH cam filter : mAP={res_cam['mAP']:.3f} rank1={res_cam.get('rank_1',0):.3f} "
      f"valid_q={res_cam['num_valid_query']}")
print(f"   WITHOUT filter  : mAP={res_nocam['mAP']:.3f} rank1={res_nocam.get('rank_1',0):.3f} "
      f"valid_q={res_nocam['num_valid_query']}")
print("\nSanity run complete.")
