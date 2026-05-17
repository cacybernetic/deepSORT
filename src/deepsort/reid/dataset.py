"""Re-Identification dataset and identity-aware sampling.

Expected directory layout:

    root/
    ├── id_0001/
    │   ├── img_001.jpg
    │   └── img_002.jpg
    ├── id_0002/
    │   └── ...
    └── ...

The folder name is the identity. The mapping ``identity_name -> int label``
is deterministic (sorted alphabetically) so checkpoints stay compatible
across runs as long as the dataset directory does not change.

The ``RandomIdentitySampler`` implements PK-sampling (P identities x K
samples per batch), which is required for batch-hard triplet mining to
produce useful triplets.
"""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageFile
from torch.utils.data import Dataset, Sampler


# Some Re-ID datasets contain slightly truncated JPEGs (esp. after cropping).
# PIL would raise; this flag tells it to load what it can instead.
ImageFile.LOAD_TRUNCATED_IMAGES = True

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PathLike = Union[str, Path]


__all__ = [
    "ReIDDataset",
    "RandomIdentitySampler",
    "scan_reid_directory",
]


# =============================================================================
# Directory scanning
# =============================================================================

def scan_reid_directory(root: PathLike) -> List[Tuple[str, str]]:
    """Walk a Re-ID directory and return ``[(image_path, identity_name), ...]``.

    Items are sorted (directories then files) so the listing is deterministic.
    Non-image files and non-directory entries at the root are skipped silently.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Re-ID directory not found: {root}")

    samples: List[Tuple[str, str]] = []
    for id_dir in sorted(root.iterdir()):
        if not id_dir.is_dir():
            continue
        identity = id_dir.name
        for img_path in sorted(id_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                samples.append((str(img_path), identity))
    return samples


# =============================================================================
# Dataset
# =============================================================================

class ReIDDataset(Dataset):
    """Folder-based Re-Identification dataset.

    Args:
        root: directory containing one sub-folder per identity.
        transform: optional callable applied to the PIL image.
        min_samples_per_id: drop identities with fewer images than this
            threshold. Default ``1`` keeps everything (the sampler will
            duplicate to reach K when needed).
        identities_subset: if given, only keep identities whose folder name
            is in this iterable. Useful to share a root across train/val
            splits while restricting to a known list.
        return_path: if True, ``__getitem__`` also returns the image path
            (handy for debugging or evaluation). Default False keeps the
            collate-friendly tuple ``(image, label)``.
    """

    def __init__(
        self,
        root: PathLike,
        transform: Optional[Callable] = None,
        min_samples_per_id: int = 1,
        identities_subset: Optional[Sequence[str]] = None,
        return_path: bool = False,
        id_to_label_map: Optional[Dict[str, int]] = None,
    ) -> None:
        """Folder-based Re-ID dataset.

        Args:
            ...existing args...
            id_to_label_map: optional pre-built ``identity_name -> int label``
                mapping. When provided, the dataset uses it directly instead
                of computing one from this directory's contents. Required to
                keep label consistency across multiple ``ReIDDataset``
                instances (e.g. an explicit ``query/`` + ``gallery/`` split,
                where the SAME identity name must get the SAME integer label
                in both datasets — otherwise CMC/mAP compares apples to oranges).
        """
        super().__init__()
        self.root = Path(root)
        self.transform = transform
        self.return_path = return_path

        # 1. Scan + count
        raw_samples = scan_reid_directory(self.root)
        if not raw_samples:
            raise RuntimeError(f"No images found under {self.root}")

        counts: Dict[str, int] = defaultdict(int)
        for _, identity in raw_samples:
            counts[identity] += 1

        # 2. Build the identity -> label mapping (two modes)
        if id_to_label_map is not None:
            # External mapping mode: the caller has already decided the
            # canonical labelling. We only filter the *samples* by the usual
            # rules; the mapping itself is taken as-is.
            self.id_to_label = dict(id_to_label_map)
            keep = {ident for ident, c in counts.items() if c >= min_samples_per_id}
            keep &= set(self.id_to_label.keys())
            if identities_subset is not None:
                keep &= set(identities_subset)
        else:
            # Auto-build mode: this dataset is standalone, label assignment
            # is derived from its own contents (sorted alphabetically).
            keep = {ident for ident, c in counts.items() if c >= min_samples_per_id}
            if identities_subset is not None:
                keep &= set(identities_subset)
            if not keep:
                raise RuntimeError(
                    f"No identity survived filtering "
                    f"(min_samples_per_id={min_samples_per_id}, "
                    f"subset_size={len(identities_subset) if identities_subset else 'N/A'})"
                )
            self.id_to_label = {ident: i for i, ident in enumerate(sorted(keep))}

        if not keep:
            raise RuntimeError(
                f"No identity in {self.root} survived filtering and the "
                f"externally provided id_to_label_map."
            )

        # 3. Reverse map + canonical identity list
        self.label_to_id: Dict[int, str] = {v: k for k, v in self.id_to_label.items()}
        self.identities: List[str] = sorted(self.id_to_label.keys())

        # 4. Final (path, label) list — only samples whose identity is in `keep`
        self.samples: List[Tuple[str, int]] = [
            (path, self.id_to_label[ident])
            for path, ident in raw_samples
            if ident in keep
        ]
        self.labels: List[int] = [label for _, label in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        if self.return_path:
            return img, label, path
        return img, label

    @property
    def num_identities(self) -> int:
        return len(self.identities)

    def __repr__(self) -> str:
        return (
            f"ReIDDataset(root='{self.root}', "
            f"num_samples={len(self.samples)}, "
            f"num_identities={self.num_identities})"
        )


# =============================================================================
# PK sampler
# =============================================================================

class RandomIdentitySampler(Sampler[int]):
    """PK identity sampler (Hermans et al., 2017).

    Each batch is built from ``P`` distinct identities, each contributing
    ``K`` samples (``batch_size = P * K``). This is the batch composition
    required by online batch-hard triplet mining.

    Identities with fewer than K images are filled with replacement so they
    can still participate in batches.

    Reproducibility:
        Call ``sampler.set_epoch(epoch)`` at the start of each epoch when
        you need deterministic shuffling (e.g., resuming training, multi-GPU).

    Args:
        labels: per-sample integer labels — typically ``dataset.labels``.
        batch_size: must be divisible by ``num_instances``.
        num_instances: K, the number of images per identity per batch.
        seed: base seed combined with the epoch for shuffling.

    Example:
        >>> sampler = RandomIdentitySampler(dataset.labels, batch_size=64, num_instances=4)
        >>> loader = DataLoader(dataset, batch_size=64, sampler=sampler, drop_last=True)
    """

    def __init__(
        self,
        labels: Sequence[int],
        batch_size: int,
        num_instances: int,
        seed: Optional[int] = None,
    ) -> None:
        if num_instances <= 0:
            raise ValueError(f"num_instances must be > 0, got {num_instances}")
        if batch_size % num_instances != 0:
            raise ValueError(
                f"batch_size ({batch_size}) must be divisible by num_instances ({num_instances})"
            )

        self.labels: List[int] = list(labels)
        self.batch_size = batch_size
        self.num_instances = num_instances                       # K
        self.num_pids_per_batch = batch_size // num_instances    # P
        self.seed = seed if seed is not None else 0
        self.epoch = 0

        # pid -> list of dataset indices
        self.index_dic: Dict[int, List[int]] = defaultdict(list)
        for idx, pid in enumerate(self.labels):
            self.index_dic[pid].append(idx)
        self.pids: List[int] = sorted(self.index_dic.keys())

        if len(self.pids) < self.num_pids_per_batch:
            raise ValueError(
                f"Not enough identities ({len(self.pids)}) for P={self.num_pids_per_batch}. "
                f"Reduce batch_size or num_instances, or add more identities."
            )

        # Estimated epoch length: each pid contributes floor(n/K) groups of K,
        # with a floor of 1 group per pid (we duplicate when needed).
        length = 0
        for pid in self.pids:
            n = max(len(self.index_dic[pid]), self.num_instances)
            length += n - (n % self.num_instances)
        # Trim to a whole number of batches
        self._length = (length // self.batch_size) * self.batch_size

    def __len__(self) -> int:
        return self._length

    def set_epoch(self, epoch: int) -> None:
        """Update the epoch counter used for deterministic shuffling."""
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self.epoch)

        # 1. For each pid, build chunks of K shuffled indices.
        batch_chunks: Dict[int, List[List[int]]] = defaultdict(list)
        for pid in self.pids:
            idxs = list(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = rng.choices(idxs, k=self.num_instances)  # with replacement
            else:
                rng.shuffle(idxs)
                # Drop the trailing remainder that does not fill a K-chunk
                idxs = idxs[: len(idxs) - len(idxs) % self.num_instances]
            for i in range(0, len(idxs), self.num_instances):
                batch_chunks[pid].append(idxs[i : i + self.num_instances])

        # 2. Repeatedly sample P pids and grab one chunk from each
        available = [pid for pid in self.pids if batch_chunks[pid]]
        out: List[int] = []
        while len(available) >= self.num_pids_per_batch:
            chosen = rng.sample(available, self.num_pids_per_batch)
            for pid in chosen:
                out.extend(batch_chunks[pid].pop(0))
                if not batch_chunks[pid]:
                    available.remove(pid)

        # 3. Trim to the declared length so __len__ matches reality exactly
        out = out[: self._length]
        return iter(out)


# =============================================================================
# Smoke test
# =============================================================================

if __name__ == "__main__":
    import shutil
    import tempfile
    from collections import Counter
    from PIL import Image as PILImage
    from torch.utils.data import DataLoader

    # Use the real eval transform so __getitem__ returns a tensor.
    from deepsort.reid.augmentations import build_eval_transforms

    # Build a tiny synthetic dataset: 10 identities x ~6 images each
    tmp = Path(tempfile.mkdtemp())
    try:
        for pid in range(10):
            (tmp / f"id_{pid:04d}").mkdir()
            for k in range(5 + (pid % 3)):
                img = PILImage.new("RGB", (128, 256), color=(pid * 25, k * 40, 100))
                img.save(tmp / f"id_{pid:04d}" / f"img_{k:03d}.jpg")

        transform = build_eval_transforms(height=256, width=128)
        ds = ReIDDataset(tmp, transform=transform)
        print(f"{ds}")
        img0, label0 = ds[0]
        print(f"First sample: image tensor shape={tuple(img0.shape)}, label={label0}")

        sampler = RandomIdentitySampler(ds.labels, batch_size=16, num_instances=4, seed=42)
        loader = DataLoader(ds, batch_size=16, sampler=sampler, num_workers=0, drop_last=True)

        for i, (imgs, labels) in enumerate(loader):
            counts = Counter(labels.tolist())
            assert all(c == 4 for c in counts.values()), f"Bad batch: {counts}"
            assert len(counts) == 4, f"Expected P=4 identities, got {len(counts)}"
            if i == 0:
                print(f"Batch 0 OK: images={tuple(imgs.shape)}, "
                      f"P={len(counts)} identities, K={list(counts.values())[0]} per id")
            if i >= 2:
                break
        print("RandomIdentitySampler OK.")
    finally:
        shutil.rmtree(tmp)
