"""
CLI: scan a Re-ID dataset and report all invalid / corrupted files.

Use this before launching a long training to make sure your dataset is
clean. The result is cached, so the next ``trainrid`` / ``evalrid``
call reuses it automatically (no re-scanning).

Usage
-----
::

    scanrid --root /path/to/dataset
    scanrid --root /path/to/dataset --paranoid       # full pixel decode
    scanrid --root /path/to/dataset --force-rescan   # ignore existing cache
    scanrid --root /path/to/dataset --min-samples 4  # also drop small ids
    scanrid --config configs/train.yaml              # read root from a YAML config
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import yaml
from loguru import logger

from deepsort.reid.datascan import (
    IMAGE_EXTS,
    filter_identities_by_min_samples,
    scan_reid_dataset,
)


def _resolve_root_from_config(config_path: Path) -> str:
    """Extract ``data.root`` (or ``data.train_root``) from a YAML config.

    Searches a few likely keys to be compatible with train.yaml,
    eval.yaml and finetune.yaml.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    candidates = [
        ("data", "root"),
        ("data", "train_root"),
        ("data", "query_root"),
        ("target_dataset", "root"),
    ]
    for section, key in candidates:
        section_data = cfg.get(section)
        if isinstance(section_data, dict) and section_data.get(key):
            return section_data[key]
    raise SystemExit(
        f"Could not find a dataset root in {config_path}. "
        f"Looked for: {', '.join(f'{s}.{k}' for s, k in candidates)}. "
        f"Pass --root explicitly instead."
    )


def _print_summary(report) -> None:
    """Print a clean, human-readable summary to stdout."""
    line = "=" * 72
    print()
    print(line)
    print(f"  Scan summary for: {report.root}")
    print(line)
    print(f"  Valid samples         : {report.num_valid}")
    print(f"  Invalid files         : {report.num_invalid}")
    print(f"  Skipped files         : {report.num_skipped}")
    print(f"  Identities            : {report.num_identities}")
    if report.num_valid > 0:
        print(
            f"  Samples per identity  : min={report.stats['min_samples_per_id']}, "
            f"max={report.stats['max_samples_per_id']}, "
            f"avg={report.stats['avg_samples_per_id']}"
        )
    if report.cache_path:
        print(f"  Cache file            : {report.cache_path}")
    print(line)

    if report.num_invalid > 0:
        print(f"\n  Invalid files ({report.num_invalid}):")
        for path, reason in report.invalid[:20]:
            print(f"    - {path}\n        reason: {reason}")
        if report.num_invalid > 20:
            print(
                f"    ... and {report.num_invalid - 20} more "
                f"(see {report.cache_path} for the full list)"
            )

    if report.num_skipped > 0:
        print(f"\n  Skipped files ({report.num_skipped}):")
        for path, reason in report.skipped[:10]:
            print(f"    - {path}\n        reason: {reason}")
        if report.num_skipped > 10:
            print(f"    ... and {report.num_skipped - 10} more")

    print()


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan a Re-ID dataset for corrupted/invalid files."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--root",
        type=str,
        help="Path to the dataset root (folder containing id_xxxx/ subfolders).",
    )
    src.add_argument(
        "--config",
        type=str,
        help="YAML config (train.yaml / eval.yaml); the dataset root is read from it.",
    )

    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Where to store the cache. Default: <root>/.reid_cache/",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        nargs="+",
        default=sorted(IMAGE_EXTS),
        help="Allowed image extensions (with leading dot).",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=32,
        help="Reject images smaller than this on either side (default: 32px).",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=10000,
        help="Reject images larger than this on either side (default: 10000px).",
    )
    parser.add_argument(
        "--paranoid",
        action="store_true",
        help="Fully decode each image (slower but strict). "
        "Catches mid-file corruption that header checks miss.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel validation threads (default: 8).",
    )
    parser.add_argument(
        "--force-rescan",
        action="store_true",
        help="Ignore any existing cache and rebuild from scratch.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Do not read or write the cache file.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=1,
        help="Drop identities with fewer than this many valid samples (default: 1, no drop).",
    )
    parser.add_argument(
        "--fail-on-invalid",
        action="store_true",
        help="Exit with code 2 if any invalid file is found.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable the progress bar.",
    )

    args = parser.parse_args(argv)

    if args.config:
        root = _resolve_root_from_config(Path(args.config))
    else:
        root = args.root

    try:
        report = scan_reid_dataset(
            root=root,
            cache_dir=args.cache_dir,
            extensions=args.extensions,
            min_size=args.min_size,
            max_size=args.max_size,
            paranoid=args.paranoid,
            num_workers=args.workers,
            force_rescan=args.force_rescan,
            use_cache=not args.no_cache,
            verbose=not args.quiet,
        )
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1

    if args.min_samples > 1:
        report = filter_identities_by_min_samples(report, args.min_samples)

    _print_summary(report)

    if args.fail_on_invalid and report.num_invalid > 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
