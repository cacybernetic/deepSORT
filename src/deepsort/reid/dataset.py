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

Dataset validation and caching
------------------------------
Sample enumeration goes through ``data_scan.scan_reid_dataset`` which:

- rejects files with unsupported extensions;
- rejects files that are not valid images (e.g. a text file renamed
  to ``.jpg``, truncated downloads, images with bogus dimensions);
- reports loose files at the dataset root as ``skipped`` (they don't
  belong to any identity);
- caches the validated file list under ``{root}/.reid_cache/`` (or a
  user-supplied directory) and rebuilds the cache automatically when
  the dataset contents change.

The cache makes the cost of validation a one-time hit: subsequent
calls (next epoch, next run, evaluation, fine-tuning) reuse the same
list at zero cost.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from loguru import logger
from PIL import Image, ImageFile
from torch.utils.data import Dataset, Sampler

from .datascan import (
    IMAGE_EXTS,
    ScanReport,
    filter_identities_by_min_samples,
    scan_reid_dataset,
)

# Some Re-ID datasets contain slightly truncated JPEGs (esp. after cropping).
# PIL would raise; this flag tells it to load what it can instead.
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Re-exported for backward compatibility with callers that imported the
# constant from this module (some older scripts do).
SUPPORTED_EXTENSIONS = set(IMAGE_EXTS)

PathLike = Union[str, Path]

# Canonical camera token in a filename: ``<pid>_c<camid>_<seq>.<ext>``.
# The merged dataset is reorganized (scripts/reorganize_merged_reid.py) so a
# single regex recovers the camera for every source pattern. Images without a
# parseable camera get camid = -1 (they never match the same-camera junk filter,
# so they behave like a unique camera — safe default for non-canonical data).
_CAMERA_RE = re.compile(r"_c(\d+)_")


def parse_camid(filename: str) -> int:
    """Extract the integer camera id from a canonical Re-ID filename.

    Returns ``-1`` when no ``_c<digits>_`` token is present.
    """
    m = _CAMERA_RE.search(Path(filename).name)
    return int(m.group(1)) if m else -1


__all__ = [
    "ReIDDataset",
    "RandomIdentitySampler",
    "scan_reid_directory",
    "parse_camid",
    "SUPPORTED_EXTENSIONS",
]


# =============================================================================
# Directory scanning (validated, cached)
# =============================================================================


def scan_reid_directory(
    root: PathLike,
    *,
    cache_dir: Optional[PathLike] = None,
    paranoid: bool = False,
    num_workers: int = 8,
    force_rescan: bool = False,
    use_cache: bool = True,
    verbose: bool = True,
    return_report: bool = False,
) -> Union[List[Tuple[str, str]], ScanReport]:
    """Walk a Re-ID directory and return ``[(image_path, identity_name), ...]``.

    Files that are not valid images (corrupted, wrong format, text files
    renamed with image extensions) are filtered out and logged. Files
    loose at the dataset root (not inside an identity folder) are
    reported as skipped. The validation result is cached so repeated
    calls on an unchanged directory are instant.

    Backward-compatibility note: the default return value is the
    ``List[Tuple[str, str]]`` shape used by the rest of the codebase.
    Set ``return_report=True`` to get the full ``ScanReport`` instead
    (useful for diagnostics).

    Parameters
    ----------
    root
        Path to the dataset root.
    cache_dir
        Where to store the validation cache. ``None`` (default) uses
        ``{root}/.reid_cache/``.
    paranoid
        If True, fully decode each image to detect mid-file corruption
        that header-only checks would miss. Slower but bulletproof.
    num_workers
        Number of threads used for parallel validation. Auto-disabled
        for very small datasets.
    force_rescan
        Skip the cache lookup; always rebuild from scratch.
    use_cache
        If False, neither read nor write the cache file.
    verbose
        Show a progress bar during scanning.
    return_report
        Return the full ``ScanReport`` instead of the
        ``List[Tuple[str, str]]`` short form.

    Returns
    -------
    list of (path, identity) tuples, sorted deterministically for
    reproducibility, or a ``ScanReport`` if ``return_report=True``.
    """
    report = scan_reid_dataset(
        root=root,
        cache_dir=cache_dir,
        paranoid=paranoid,
        num_workers=num_workers,
        force_rescan=force_rescan,
        use_cache=use_cache,
        verbose=verbose,
    )
    if return_report:
        return report
    # Sort so the listing is deterministic across runs (the scanner
    # already does this internally, but we sort defensively here to
    # match the original scan_reid_directory contract).
    samples = report.get_samples()
    samples.sort(key=lambda x: (x[1], x[0]))
    return samples


# =============================================================================
# Dataset
# =============================================================================


class ReIDDataset(Dataset):
    """Folder-based Re-Identification dataset with automatic validation.

    Args:
        root: directory containing one sub-folder per identity.
        transform: optional callable applied to the PIL image.
        min_samples_per_id: drop identities with fewer images than this
            threshold. Default ``1`` keeps everything (the sampler will
            duplicate to reach K when needed). For batch-hard triplet
            training, set this to ``K`` so PK sampling has at least one
            usable group per kept identity.
        identities_subset: if given, only keep identities whose folder
            name is in this iterable. Used by ``make_train_val_split``
            to share a root across train/val splits while restricting
            each to a known list.
        return_path: if True, ``__getitem__`` also returns the image
            path (handy for debugging or evaluation). Default ``False``
            keeps the collate-friendly tuple ``(image, label)``.
        id_to_label_map: optional pre-built ``identity_name -> int
            label`` mapping. When provided, the dataset uses it
            directly instead of computing one from this directory's
            contents. Required to keep label consistency across
            multiple ``ReIDDataset`` instances (e.g. an explicit
            ``query/`` + ``gallery/`` split where the same identity
            name must get the same integer label in both datasets).
        cache_dir: where to store the validation cache. ``None``
            (default) uses ``{root}/.reid_cache/``. Useful when the
            dataset directory is read-only or shared between users.
        paranoid_scan: if True, fully decode every image during the
            initial scan to catch mid-file corruption. Default False
            (header-only check, much faster).
        scan_workers: number of threads for parallel scan validation.
        force_rescan: rebuild the cache from scratch on construction.
        use_scan_cache: if False, neither read nor write the cache.
        verbose_scan: show a progress bar during the initial scan.
    """

    def __init__(
        self,
        root: PathLike,
        transform: Optional[Callable] = None,
        min_samples_per_id: int = 1,
        max_samples_per_id: Optional[int] = None,
        identities_subset: Optional[Sequence[str]] = None,
        return_path: bool = False,
        return_camid: bool = False,
        id_to_label_map: Optional[Dict[str, int]] = None,
        # --- Scan options (forwarded to data_scan.scan_reid_dataset) ---
        cache_dir: Optional[PathLike] = None,
        paranoid_scan: bool = False,
        scan_workers: int = 8,
        force_rescan: bool = False,
        use_scan_cache: bool = True,
        verbose_scan: bool = True,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.transform = transform
        self.return_path = return_path
        self.return_camid = return_camid

        # 1. Scan with validation + cache. The scanner enforces:
        #      - extension whitelist
        #      - PIL-decodable header
        #      - reasonable dimensions
        #      - files inside identity folders only
        #    Whatever the scanner returns in `valid` is guaranteed to
        #    be loadable by __getitem__ (modulo external mutation after
        #    construction, which we still defend against).
        report: ScanReport = scan_reid_dataset(
            root=self.root,
            cache_dir=cache_dir,
            paranoid=paranoid_scan,
            num_workers=scan_workers,
            force_rescan=force_rescan,
            use_cache=use_scan_cache,
            verbose=verbose_scan,
        )

        # Apply min-samples-per-id at the scanner level so dropped
        # identities are recorded in `skipped` (visible in the cache
        # JSON for inspection).
        report = filter_identities_by_min_samples(report, min_samples_per_id)
        raw_samples: List[Tuple[str, str]] = report.get_samples()

        if not raw_samples:
            raise RuntimeError(
                f"No valid samples found under {self.root}. "
                f"Scan reported {report.num_valid} valid, {report.num_invalid} "
                f"invalid, {report.num_skipped} skipped files. "
                f"Inspect {report.cache_path} for the full diagnostic."
            )

        # Per-identity counts (after scan + min_samples filter).
        counts: Dict[str, int] = defaultdict(int)
        for _, identity in raw_samples:
            counts[identity] += 1

        # 2. Build the identity -> label mapping (two modes)
        if id_to_label_map is not None:
            # External mapping mode: the caller has already decided
            # the canonical labelling. We only filter the *samples* by
            # the usual rules; the mapping itself is taken as-is.
            self.id_to_label = dict(id_to_label_map)
            keep = set(counts.keys())
            keep &= set(self.id_to_label.keys())
            if identities_subset is not None:
                keep &= set(identities_subset)
        else:
            # Auto-build mode: this dataset is standalone, label
            # assignment is derived from its own contents (sorted).
            keep = set(counts.keys())
            if identities_subset is not None:
                keep &= set(identities_subset)
            if not keep:
                raise RuntimeError(
                    f"No identity survived filtering under {self.root} "
                    f"(min_samples_per_id={min_samples_per_id}, "
                    f"subset_size="
                    f"{len(identities_subset) if identities_subset else 'N/A'})"
                )
            self.id_to_label = {ident: i for i, ident in enumerate(sorted(keep))}

        if not keep:
            raise RuntimeError(
                f"No identity in {self.root} survived filtering with "
                f"the externally provided id_to_label_map."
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

        # Optional: cap the number of samples per identity. Useful on
        # resource-constrained training (fewer redundant frames -> fewer
        # steps/epoch) with minimal accuracy cost. We pick an evenly-spaced
        # subset of each identity's (sorted) samples so the kept frames stay
        # spread across cameras/time rather than collapsing onto one camera.
        if max_samples_per_id is not None and max_samples_per_id > 0:
            by_label: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
            for path, label in sorted(self.samples):
                by_label[label].append((path, label))
            capped: List[Tuple[str, int]] = []
            for label, items in by_label.items():
                if len(items) <= max_samples_per_id:
                    capped.extend(items)
                else:
                    # Evenly-spaced indices across the full list.
                    idxs = [
                        round(i * (len(items) - 1) / (max_samples_per_id - 1))
                        for i in range(max_samples_per_id)
                    ] if max_samples_per_id > 1 else [0]
                    seen: set = set()
                    for j in idxs:
                        if j not in seen:
                            seen.add(j)
                            capped.append(items[j])
            self.samples = capped

        self.labels: List[int] = [label for _, label in self.samples]
        # Per-sample camera id (parsed from filename), parallel to self.samples.
        self.camids: List[int] = [parse_camid(path) for path, _ in self.samples]

        # Stash the scan report so callers can introspect (number of
        # invalid files dropped, cache path, etc.) without re-scanning.
        self._scan_report: ScanReport = report

        # Surface a concise summary at construction time. This is
        # silent in non-verbose mode (verbose_scan=False).
        if verbose_scan:
            logger.info(
                f"ReIDDataset('{self.root.name}'): "
                f"{len(self.samples)} sample(s), "
                f"{len(self.identities)} identity(ies) "
                f"({report.num_invalid} invalid file(s) excluded)"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        # Defense in depth: even though the scanner validated this file,
        # it might have been deleted or corrupted between scan and now.
        # We let the exception propagate by default — silent fallback
        # would mask real data issues during training.
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        # Return shape: (img, label[, camid][, path]). Extra fields are appended
        # in a fixed order so callers can rely on positional unpacking.
        out: tuple = (img, label)
        if self.return_camid:
            out = out + (self.camids[index],)
        if self.return_path:
            out = out + (path,)
        return out

    @property
    def num_identities(self) -> int:
        return len(self.identities)

    @property
    def scan_report(self) -> ScanReport:
        """The ``ScanReport`` produced when this dataset was built."""
        return self._scan_report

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
        self.num_instances = num_instances  # K
        self.num_pids_per_batch = batch_size // num_instances  # P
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

    # Build a tiny synthetic dataset: 10 identities x ~6 images each,
    # plus a corrupt file and a stray file at the root to exercise the
    # validation path.
    tmp = Path(tempfile.mkdtemp())
    try:
        for pid in range(10):
            (tmp / f"id_{pid:04d}").mkdir()
            for k in range(5 + (pid % 3)):
                img = PILImage.new("RGB", (128, 256), color=(pid * 25, k * 40, 100))
                img.save(tmp / f"id_{pid:04d}" / f"img_{k:03d}.jpg")

        # --- Trash files to verify they're rejected ---
        # A text file pretending to be a JPEG.
        (tmp / "id_0000" / "fake.jpg").write_text("this is not an image")
        # A loose file at the dataset root.
        (tmp / "README.txt").write_text("some metadata")
        # A real image at the root (still skipped: not in an identity folder).
        PILImage.new("RGB", (64, 64)).save(tmp / "preview.jpg")

        ds = ReIDDataset(tmp, verbose_scan=True)
        print(f"{ds}")
        report = ds.scan_report
        print(
            f"Scan: {report.num_valid} valid, "
            f"{report.num_invalid} invalid, "
            f"{report.num_skipped} skipped"
        )
        # Sanity: the fake.jpg should be in invalid, the two root files in skipped.
        assert report.num_invalid >= 1, "Renamed text file should be detected"
        assert report.num_skipped >= 2, "Root-level files should be skipped"

        print(f"First sample shape: image={ds[0][0].size}, label={ds[0][1]}")

        # --- Second construction should hit the cache (instant) ---
        ds2 = ReIDDataset(tmp, verbose_scan=False)
        assert len(ds2) == len(ds), "Cache returned a different sample count"
        print("Cache reuse: OK")

        # --- Sampler ---
        sampler = RandomIdentitySampler(
            ds.labels, batch_size=16, num_instances=4, seed=42
        )
        loader = DataLoader(
            ds, batch_size=16, sampler=sampler, num_workers=0, drop_last=True
        )

        for i, (imgs, labels) in enumerate(loader):
            counts = Counter(labels.tolist())
            assert all(c == 4 for c in counts.values()), f"Bad batch: {counts}"
            assert len(counts) == 4, f"Expected P=4 identities, got {len(counts)}"
            if i == 0:
                print(
                    f"Batch 0 OK: P={len(counts)} identities, K={list(counts.values())[0]} per id"
                )
            if i >= 2:
                break
        print("RandomIdentitySampler OK.")
    finally:
        shutil.rmtree(tmp)
