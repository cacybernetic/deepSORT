#!/usr/bin/env python3
"""Reorganize a flat Re-ID dataset (DukeMTMC-reID, Market-1501, MSMT17)
into the id_xxxx/*.jpg layout expected by deepsort.reid.dataset.ReIDDataset.

Filename convention recognised: <pid>_c<cam>_<frame>.jpg
Distractor images with pid <= 0 are skipped (Market-1501 convention).

Usage:
    python scripts/reorganize_reid_dataset.py \\
        --src /path/to/DukeMTMC-reID/bounding_box_train \\
        --dst /path/to/dukemtmc_reid_train \\
        --mode link
"""

import argparse
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

FILENAME_RE = re.compile(r"^(-?\d+)_c\d+.*\.(jpg|jpeg|png|bmp)$", re.IGNORECASE)


def reorganize(src: Path, dst: Path, mode: str) -> None:
    if not src.is_dir():
        sys.exit(f"Source not found: {src}")

    dst.mkdir(parents=True, exist_ok=True)
    counts: dict[int, int] = defaultdict(int)
    skipped_bad_name = 0
    skipped_distractor = 0
    total_files = 0

    for img_path in sorted(src.iterdir()):
        if not img_path.is_file():
            continue
        total_files += 1
        m = FILENAME_RE.match(img_path.name)
        if m is None:
            skipped_bad_name += 1
            continue
        pid = int(m.group(1))
        if pid <= 0:
            # Market-1501 distractors / junk
            skipped_distractor += 1
            continue

        id_dir = dst / f"id_{pid:04d}"
        id_dir.mkdir(parents=True, exist_ok=True)
        target = id_dir / img_path.name
        if target.exists() or target.is_symlink():
            continue

        if mode == "copy":
            shutil.copy2(img_path, target)
        elif mode == "move":
            shutil.move(str(img_path), str(target))
        elif mode == "link":
            target.symlink_to(img_path.resolve())

        counts[pid] += 1

    if not counts:
        sys.exit("No valid images found. Check --src and the filename convention.")

    n_imgs = sum(counts.values())
    sizes = sorted(counts.values())
    print(f"Scanned     : {total_files} files in {src}")
    print(f"Reorganized : {n_imgs} images into {len(counts)} identities")
    print(f"Mode        : {mode}")
    print(f"Skipped     : {skipped_bad_name} bad-name, {skipped_distractor} distractor")
    print(
        f"Samples/id  : min={sizes[0]}, median={sizes[len(sizes) // 2]}, max={sizes[-1]}, "
        f"mean={n_imgs / len(counts):.1f}"
    )
    print(f"Output      : {dst.resolve()}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--src",
        required=True,
        type=Path,
        help="Source directory with flat layout (e.g. bounding_box_train)",
    )
    p.add_argument(
        "--dst",
        required=True,
        type=Path,
        help="Destination directory; will be created (e.g. dukemtmc_reid_train)",
    )
    p.add_argument(
        "--mode",
        choices=("link", "copy", "move"),
        default="link",
        help="link (default, symlinks, no disk cost), copy, or move",
    )
    args = p.parse_args()
    reorganize(args.src, args.dst, args.mode)


if __name__ == "__main__":
    main()
