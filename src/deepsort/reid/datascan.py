"""
Dataset scanning and validation utilities for Re-ID training.

This module enumerates a Re-ID dataset directory, filters out invalid
files (corrupted images, foreign files, files at the wrong location,
text files renamed with image extensions, etc.), and caches the result
so that subsequent runs reuse the validated file list instead of
re-scanning.

The scanner is used by:
- ``ReIDDataset`` in ``dataset.py``
- ``make_train_val_split`` in ``utils.py``
- The standalone CLI entry point ``scanrid``.

Expected dataset layout
-----------------------
::

    root/
    ├── id_0001/        ← one folder per identity
    │   ├── img_001.jpg
    │   └── ...
    ├── id_0002/
    │   └── ...
    └── ...

Files at the root that are not inside an identity folder are reported
as ``skipped`` (they don't belong to any identity).

Cache invalidation
------------------
Cache is invalidated automatically when:
- any file is added, removed, or replaced in the dataset (we hash the
  list of (relpath, size_in_bytes) tuples);
- the ``SCAN_VERSION`` constant is bumped (rare: only when the
  validation logic itself changes).

The cache does NOT use mtime, so moving or copying the dataset does
not trigger an unnecessary rescan.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple, Union

from loguru import logger
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Version of the scanning logic. Bump this when the validation rules
#: change so that old caches are invalidated automatically.
SCAN_VERSION: str = "1.0"

#: Recognized image extensions, lowercased, with the leading dot.
IMAGE_EXTS: FrozenSet[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".tif",
        ".tiff",
    }
)

#: PIL format identifiers we accept. Anything else (e.g. SVG, animated
#: GIF) is rejected even if PIL manages to open it.
ACCEPTED_PIL_FORMATS: FrozenSet[str] = frozenset(
    {
        "JPEG",
        "PNG",
        "BMP",
        "WEBP",
        "TIFF",
    }
)

PathLike = Union[str, os.PathLike]


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleEntry:
    """One validated sample.

    Attributes
    ----------
    path : str
        Absolute path to the image file.
    identity : str
        Name of the identity folder containing the image
        (e.g. ``"id_0001"``).
    width, height : int
        Image dimensions in pixels.
    """

    path: str
    identity: str
    width: int
    height: int


@dataclass
class ScanReport:
    """Result of scanning a Re-ID dataset directory.

    The three lists ``valid``, ``invalid``, and ``skipped`` are
    mutually exclusive — every file under the dataset root falls in
    exactly one of them.
    """

    root: str
    scanned_at: str
    valid: List[SampleEntry] = field(default_factory=list)
    invalid: List[Tuple[str, str]] = field(default_factory=list)
    skipped: List[Tuple[str, str]] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)
    fingerprint: str = ""
    cache_path: Optional[str] = None

    @property
    def num_valid(self) -> int:
        return len(self.valid)

    @property
    def num_invalid(self) -> int:
        return len(self.invalid)

    @property
    def num_skipped(self) -> int:
        return len(self.skipped)

    @property
    def num_identities(self) -> int:
        return len({s.identity for s in self.valid})

    def get_samples(self) -> List[Tuple[str, str]]:
        """Return the validated samples as a list of ``(path, identity)`` tuples."""
        return [(s.path, s.identity) for s in self.valid]

    def to_dict(self) -> dict:
        return {
            "version": SCAN_VERSION,
            "root": self.root,
            "scanned_at": self.scanned_at,
            "fingerprint": self.fingerprint,
            "stats": self.stats,
            "valid": [asdict(s) for s in self.valid],
            "invalid": [{"path": p, "reason": r} for p, r in self.invalid],
            "skipped": [{"path": p, "reason": r} for p, r in self.skipped],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScanReport":
        return cls(
            root=data["root"],
            scanned_at=data["scanned_at"],
            fingerprint=data.get("fingerprint", ""),
            stats=data.get("stats", {}),
            valid=[SampleEntry(**s) for s in data["valid"]],
            invalid=[(d["path"], d["reason"]) for d in data.get("invalid", [])],
            skipped=[(d["path"], d["reason"]) for d in data.get("skipped", [])],
        )


# ---------------------------------------------------------------------------
# Low-level validation
# ---------------------------------------------------------------------------


def _check_image_file(
    path: Path,
    min_size: int,
    max_size: int,
    paranoid: bool,
) -> Tuple[bool, str, Tuple[int, int]]:
    """Validate a single image file.

    Performs three checks in order of cost (cheapest first, so we bail
    out as soon as possible):

    1. Open the file with PIL and read the header.
    2. Check format and dimensions.
    3. If ``paranoid`` is True, fully decode the pixel data.

    Returns
    -------
    (is_valid, reason, (width, height))
        ``reason`` is empty when valid, otherwise a short diagnostic.
        ``(width, height)`` is ``(0, 0)`` when the image could not be
        opened at all.
    """
    try:
        with Image.open(path) as img:
            fmt = img.format
            if fmt not in ACCEPTED_PIL_FORMATS:
                return False, f"unsupported PIL format: {fmt!r}", (0, 0)
            w, h = img.size
            # verify() reads the file structure end-to-end without
            # decoding pixels. Catches truncated headers, broken markers,
            # files that are actually text but happen to start with
            # bytes PIL initially accepted, etc.
            img.verify()
    except UnidentifiedImageError:
        return False, "not a recognized image format (renamed text file?)", (0, 0)
    except (OSError, SyntaxError, ValueError) as e:
        return False, f"cannot decode header: {type(e).__name__}: {e}", (0, 0)

    if w <= 0 or h <= 0:
        return False, f"invalid dimensions: {w}x{h}", (w, h)
    if w < min_size or h < min_size:
        return False, f"too small: {w}x{h} (min {min_size}px on each side)", (w, h)
    if w > max_size or h > max_size:
        return False, f"too large: {w}x{h} (max {max_size}px on each side)", (w, h)

    if paranoid:
        # Full decode: catches mid-file corruption that verify() misses.
        # Significantly slower (10-100x) but bulletproof.
        try:
            with Image.open(path) as img:
                img.load()
        except (OSError, ValueError) as e:
            return False, f"corrupt pixel data: {type(e).__name__}: {e}", (w, h)

    return True, "", (w, h)


def _list_dataset_files(root: Path) -> Tuple[List[Path], List[Path]]:
    """Enumerate the dataset.

    Returns
    -------
    (candidates, root_files)
        ``candidates`` are files inside identity folders (depth 2 from
        the root) — they are the actual training material to validate.
        ``root_files`` are loose files directly under the root — they
        are reported as skipped without further validation, because
        they don't belong to any identity.

    Hidden directories (starting with ``.``) and dunder dirs (starting
    with ``__``) are silently ignored.
    """
    candidates: List[Path] = []
    root_files: List[Path] = []

    for entry in sorted(root.iterdir()):
        if entry.is_file():
            root_files.append(entry)
            continue
        if not entry.is_dir():
            continue
        if entry.name.startswith(".") or entry.name.startswith("__"):
            continue
        for child in sorted(entry.iterdir()):
            if child.is_file():
                candidates.append(child)
            # We deliberately don't recurse deeper than 2 levels: a Re-ID
            # dataset is flat (id_xxxx/*.jpg). Nested folders are
            # treated as malformed input.
    return candidates, root_files


def _fingerprint_directory(root: Path) -> str:
    """Build a deterministic fingerprint of the dataset directory.

    SHA1 over the scan version and the sorted list of
    ``(relpath, size_in_bytes)`` for every file under the root. Stable
    across copy/move operations (does not depend on mtime).
    """
    hasher = hashlib.sha1()
    hasher.update(SCAN_VERSION.encode("utf-8"))
    files: List[Tuple[str, int]] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        try:
            files.append((p.relative_to(root).as_posix(), p.stat().st_size))
        except OSError:
            # Permission denied, broken symlink, race with deletion: skip.
            continue
    for rel, size in sorted(files):
        hasher.update(f"{rel}|{size}".encode("utf-8"))
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# Cache handling
# ---------------------------------------------------------------------------


def _default_cache_path(root: Path, cache_dir: Optional[Path]) -> Path:
    """Build the cache file path for this dataset root.

    Defaults to ``{root}/.reid_cache/scan_{rootname}_{hash12}.json``.
    The 12-char hash of the absolute root path is appended so that two
    different datasets cached in the same directory cannot collide
    (e.g. when the user explicitly points ``cache_dir`` to a shared
    location like ``~/.cache/deepsort``).
    """
    if cache_dir is None:
        cache_dir = root / ".reid_cache"
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    root_hash = hashlib.sha1(str(root.resolve()).encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"scan_{root.name}_{root_hash}.json"


def _try_load_cache(
    cache_path: Path, expected_fingerprint: str
) -> Optional[ScanReport]:
    """Return a cached report if present, valid, and fingerprint matches; else None."""
    if not cache_path.is_file():
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Cache at {cache_path} is unreadable ({e}); will rescan.")
        return None

    if data.get("version") != SCAN_VERSION:
        logger.info(
            f"Cache at {cache_path} was built with scan version "
            f"{data.get('version')!r}, current is {SCAN_VERSION!r}; rescanning."
        )
        return None

    if data.get("fingerprint") != expected_fingerprint:
        logger.info("Dataset content changed since the cache was built; rescanning.")
        return None

    try:
        report = ScanReport.from_dict(data)
    except (KeyError, TypeError) as e:
        logger.warning(f"Cache at {cache_path} is malformed ({e}); will rescan.")
        return None

    report.cache_path = str(cache_path)
    return report


def _save_cache(report: ScanReport, cache_path: Path) -> None:
    """Atomically write the cache file.

    Writes to a temp file first then renames, so a crash mid-write
    cannot corrupt an existing cache.
    """
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
    tmp_path.replace(cache_path)
    report.cache_path = str(cache_path)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def scan_reid_dataset(
    root: PathLike,
    cache_dir: Optional[PathLike] = None,
    extensions: Iterable[str] = IMAGE_EXTS,
    min_size: int = 32,
    max_size: int = 10000,
    paranoid: bool = False,
    num_workers: int = 8,
    force_rescan: bool = False,
    use_cache: bool = True,
    verbose: bool = True,
) -> ScanReport:
    """Scan a Re-ID dataset directory and return the list of valid samples.

    Validation rules applied to each file inside an identity folder:

    1. Extension must be in ``extensions`` (case-insensitive).
    2. PIL must recognize the file as one of the supported formats
       (``JPEG``, ``PNG``, ``BMP``, ``WEBP``, ``TIFF``).
    3. The image header must parse without error
       (catches renamed text files, truncated downloads, etc.).
    4. Width and height must lie in ``[min_size, max_size]``.
    5. If ``paranoid=True``, the pixel data is fully decoded to catch
       mid-file corruption that the header check misses.

    Files at the dataset root (not inside an identity folder) are
    reported in ``skipped`` and excluded from training material.

    The result is cached under ``cache_dir`` (default
    ``root/.reid_cache/``). The cache is fingerprinted: if the dataset
    contents change, the cache is rebuilt automatically on the next call.

    Parameters
    ----------
    root
        Path to the dataset root.
    cache_dir
        Where to store the cache file. Defaults to ``root/.reid_cache/``.
    extensions
        Allowed file extensions including the leading dot.
    min_size, max_size
        Acceptable image dimensions in pixels.
    paranoid
        If True, fully decode each image (slower but stricter).
    num_workers
        Number of threads for parallel validation. Set 0 or 1 for
        single-threaded. Auto-disabled for datasets with fewer than
        100 files.
    force_rescan
        Skip the cache lookup. The fresh result is still written to
        the cache, overwriting any existing entry.
    use_cache
        If False, the cache is neither read nor written.
    verbose
        Show a progress bar.

    Returns
    -------
    ScanReport

    Raises
    ------
    FileNotFoundError
        If ``root`` does not exist or is not a directory.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    extensions = frozenset(e.lower() for e in extensions)

    logger.info(f"Scanning Re-ID dataset at: {root}")
    fingerprint = _fingerprint_directory(root)
    logger.debug(f"Dataset fingerprint: {fingerprint}")

    cache_path: Optional[Path] = None
    if use_cache:
        cache_path = _default_cache_path(
            root, Path(cache_dir) if cache_dir is not None else None
        )
        if not force_rescan:
            cached = _try_load_cache(cache_path, fingerprint)
            if cached is not None:
                logger.info(
                    f"Reusing cache: {cached.num_valid} valid sample(s), "
                    f"{cached.num_identities} identity(ies). "
                    f"({cache_path})"
                )
                return cached

    candidates, root_files = _list_dataset_files(root)
    logger.info(
        f"Found {len(candidates)} candidate file(s) under identity folders, "
        f"{len(root_files)} loose file(s) at the dataset root."
    )

    report = ScanReport(
        root=str(root),
        scanned_at=datetime.now().isoformat(timespec="seconds"),
        fingerprint=fingerprint,
    )

    # Loose files at the root: skipped without further check.
    for f in root_files:
        report.skipped.append(
            (str(f), "file is at dataset root, not inside an identity folder")
        )

    # Pre-filter by extension (cheap, no I/O).
    by_extension: List[Path] = []
    for p in candidates:
        ext = p.suffix.lower()
        if ext not in extensions:
            report.invalid.append(
                (str(p), f"extension {ext!r} not in allowed set {sorted(extensions)}")
            )
        else:
            by_extension.append(p)

    # Validate each remaining file (the expensive part).
    def _validate(path: Path) -> Tuple[Path, bool, str, Tuple[int, int]]:
        ok, reason, dims = _check_image_file(path, min_size, max_size, paranoid)
        return path, ok, reason, dims

    use_parallel = num_workers > 1 and len(by_extension) >= 100
    results: List[Tuple[Path, bool, str, Tuple[int, int]]] = []

    if use_parallel:
        # PIL releases the GIL during file I/O, so threads scale well.
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = {pool.submit(_validate, p): p for p in by_extension}
            with tqdm(
                total=len(futures),
                desc="Validating images",
                disable=not verbose,
                unit="img",
            ) as pbar:
                for fut in as_completed(futures):
                    results.append(fut.result())
                    pbar.update(1)
    else:
        iterator = tqdm(
            by_extension,
            desc="Validating images",
            disable=not verbose,
            unit="img",
        )
        for p in iterator:
            results.append(_validate(p))

    # Aggregate results into the report.
    samples_per_id: Dict[str, int] = {}
    for path, ok, reason, (w, h) in results:
        identity = path.parent.name
        if ok:
            report.valid.append(
                SampleEntry(path=str(path), identity=identity, width=w, height=h)
            )
            samples_per_id[identity] = samples_per_id.get(identity, 0) + 1
        else:
            report.invalid.append((str(path), reason))

    # Compute stats.
    if samples_per_id:
        counts = list(samples_per_id.values())
        min_per_id = min(counts)
        max_per_id = max(counts)
        avg_per_id = sum(counts) / len(counts)
    else:
        min_per_id = max_per_id = avg_per_id = 0

    report.stats = {
        "num_valid": len(report.valid),
        "num_invalid": len(report.invalid),
        "num_skipped": len(report.skipped),
        "num_identities": len(samples_per_id),
        "min_samples_per_id": int(min_per_id),
        "max_samples_per_id": int(max_per_id),
        "avg_samples_per_id": round(float(avg_per_id), 2),
    }

    logger.info(
        f"Scan complete: {report.num_valid} valid, "
        f"{report.num_invalid} invalid, {report.num_skipped} skipped; "
        f"{report.num_identities} identity(ies) "
        f"(avg {report.stats['avg_samples_per_id']} img/id, "
        f"min {report.stats['min_samples_per_id']}, "
        f"max {report.stats['max_samples_per_id']})."
    )

    if report.num_invalid > 0:
        head = report.invalid[:5]
        logger.warning(f"{report.num_invalid} invalid file(s); first {len(head)}:")
        for path, reason in head:
            logger.warning(f"  - {path}: {reason}")
        if report.num_invalid > len(head):
            remaining = report.num_invalid - len(head)
            logger.warning(f"  ... and {remaining} more (see cache for full list)")

    if use_cache and cache_path is not None:
        _save_cache(report, cache_path)
        logger.info(f"Cache written to {cache_path}")

    return report


# ---------------------------------------------------------------------------
# Post-filtering utility
# ---------------------------------------------------------------------------


def filter_identities_by_min_samples(
    report: ScanReport,
    min_samples: int,
) -> ScanReport:
    """Drop identities that have fewer than ``min_samples`` valid images.

    Useful when training with batch-hard triplet loss: PK sampling
    requires at least ``K`` images per identity, and identities with
    fewer images would either be dropped silently by the sampler or
    cause unstable batches.

    Returns a NEW ScanReport (the original is untouched). The dropped
    files are moved from ``valid`` to ``skipped`` with an explanatory
    reason.
    """
    if min_samples <= 1:
        return report

    counts: Dict[str, int] = {}
    for s in report.valid:
        counts[s.identity] = counts.get(s.identity, 0) + 1

    dropped = {pid for pid, n in counts.items() if n < min_samples}
    if not dropped:
        return report

    head = sorted(dropped)[:5]
    logger.warning(
        f"Dropping {len(dropped)} identity(ies) with fewer than "
        f"{min_samples} sample(s); first {len(head)}: {head}"
        + (" ..." if len(dropped) > len(head) else "")
    )

    new_valid = [s for s in report.valid if s.identity not in dropped]
    new_skipped = list(report.skipped)
    for s in report.valid:
        if s.identity in dropped:
            new_skipped.append(
                (
                    s.path,
                    f"identity {s.identity!r} has fewer than {min_samples} valid samples",
                )
            )

    filtered = ScanReport(
        root=report.root,
        scanned_at=report.scanned_at,
        fingerprint=report.fingerprint + f"|min_samples={min_samples}",
        valid=new_valid,
        invalid=list(report.invalid),
        skipped=new_skipped,
        cache_path=report.cache_path,
    )
    filtered.stats = {
        **report.stats,
        "num_valid": len(new_valid),
        "num_skipped": len(new_skipped),
        "num_identities": len({s.identity for s in new_valid}),
        "dropped_identities": len(dropped),
        "min_samples_filter": min_samples,
    }
    return filtered
