#!/usr/bin/env python3
"""Unify camera labelling across a *merged* Re-ID dataset.

The merged dataset already follows the ``id_xxxx/`` identity-folder layout,
but the image filenames come from several source datasets, each with its own
naming convention. This script recovers the **camera id** from every filename
(four supported patterns) and rewrites the dataset so that a single uniform
regex ``_c(\\d+)_`` recovers the camera everywhere — which is what the
Market-1501 evaluation protocol (cross-camera junk removal) needs.

Supported filename patterns
---------------------------
1. DukeMTMC ............ ``6179_c8_f0051690.jpg``      -> camera ``_c(\\d+)_``      (``c8``)
2. MSMT-like .......... ``2489_015_05_0144...jpg``      -> 3rd ``_``-field           (``05``)
3. Market-1501 ........ ``0855_c3s2_192938_00.jpg``     -> ``c(\\d+)s(\\d+)`` token   (``c3s2``)
4. Quad ............... ``1_441_1_01.png``              -> first three fields         (``1_441_1``)

Each distinct *source camera token* is mapped to a unique integer camera id.
Because a given identity folder only ever contains images from a single source
dataset, cross-source token collisions are harmless; we still assign globally
unique integers for cleanliness.

Output
------
``<dst>/{train,test}/id_xxxx/<pid>_c<camid>_<seq>.<ext>``  (symlinks by default)
``<dst>/camera_map.json``   token -> int camera id
``<dst>/manifest.csv``      new_path, pid, camid, token, pattern, original_path

Usage
-----
    python scripts/reorganize_merged_reid.py \\
        --src /home/mokira3d48/datasets/reid_dataset_merge \\
        --dst /home/mokira3d48/datasets/reid_dataset_merge_cam \\
        --mode link

Non-destructive: the source dataset is never modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional, Tuple

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "test")

# Market-1501 camera token: ``c<cam>s<seq>``
_MARKET_RE = re.compile(r"c(\d+)s(\d+)")
# DukeMTMC camera token: ``_c<cam>_``
_DUKE_RE = re.compile(r"_c(\d+)_")


def extract_camera(stem: str, market_mode: str = "full") -> Tuple[Optional[str], str]:
    """Return ``(camera_token, pattern_name)`` for an image *stem* (no ext).

    ``camera_token`` is ``None`` only when no pattern matches (caller skips).
    ``market_mode``: ``"full"`` keeps ``c3s2`` as one camera (user spec);
    ``"cam"`` collapses sequences so ``c3s1`` and ``c3s2`` share camera ``c3``.
    """
    # Pattern 3 (Market) — checked first because the ``c\d+s\d+`` token is the
    # most specific; a Duke ``_cN_`` never contains the trailing ``sN``.
    m = _MARKET_RE.search(stem)
    if m:
        if market_mode == "cam":
            return f"m{m.group(1)}", "P3_market"
        return f"m{m.group(1)}s{m.group(2)}", "P3_market"

    # Pattern 1 (DukeMTMC)
    m = _DUKE_RE.search(stem)
    if m:
        return f"d{m.group(1)}", "P1_duke"

    fields = stem.split("_")

    # Pattern 4 (quad): exactly four all-numeric fields, e.g. ``1_441_1_01``.
    # The camera is the first three fields joined.
    if len(fields) == 4 and all(f.isdigit() for f in fields):
        return f"q{fields[0]}_{fields[1]}_{fields[2]}", "P4_quad"

    # Pattern 2 (MSMT-like): ``pid_xxx_CAM_...`` — the 3rd field is the camera.
    if len(fields) >= 4 and fields[0].isdigit() and fields[2].isdigit():
        return f"t{fields[2]}", "P2_msmt"

    return None, "UNKNOWN"


def pid_from_folder(folder_name: str) -> str:
    """``id_4200`` -> ``4200`` (kept as a zero-padded string for nice names)."""
    name = folder_name
    if name.startswith("id_"):
        name = name[3:]
    return name


def collect(src: Path, market_mode: str):
    """First pass: enumerate every image and resolve its camera token.

    Returns ``(records, token_counter, skipped)`` where each record is a dict
    with keys: split, pid, folder, original (Path), stem, ext, token, pattern.
    """
    records = []
    token_counter: Counter = Counter()
    skipped = []

    for split in SPLITS:
        split_dir = src / split
        if not split_dir.is_dir():
            print(f"  [warn] missing split dir: {split_dir}", file=sys.stderr)
            continue
        for folder in sorted(os.listdir(split_dir)):
            fdir = split_dir / folder
            if not fdir.is_dir():
                continue
            pid = pid_from_folder(folder)
            for fn in sorted(os.listdir(fdir)):
                path = fdir / fn
                if not path.is_file():
                    continue
                stem, ext = os.path.splitext(fn)
                ext = ext.lower()
                if ext not in IMAGE_EXTS:
                    skipped.append((str(path), f"non-image ext '{ext}'"))
                    continue
                token, pattern = extract_camera(stem, market_mode)
                if token is None:
                    skipped.append((str(path), "no camera pattern matched"))
                    continue
                token_counter[token] += 1
                records.append(dict(
                    split=split, pid=pid, folder=folder, original=path,
                    stem=stem, ext=ext, token=token, pattern=pattern,
                ))
    return records, token_counter, skipped


def materialize(dst: Path, src_record, camid: int, seq: int, mode: str) -> Path:
    """Create the canonical output file (symlink / copy / move) and return it."""
    out_dir = dst / src_record["split"] / src_record["folder"]
    out_dir.mkdir(parents=True, exist_ok=True)
    new_name = f"{src_record['pid']}_c{camid:03d}_{seq:06d}{src_record['ext']}"
    out_path = out_dir / new_name
    if out_path.exists() or out_path.is_symlink():
        out_path.unlink()
    original = src_record["original"].resolve()
    if mode == "link":
        os.symlink(original, out_path)
    elif mode == "copy":
        shutil.copy2(original, out_path)
    elif mode == "move":
        shutil.move(str(original), out_path)
    else:
        raise ValueError(f"unknown mode: {mode}")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, type=Path,
                   help="Merged dataset root (contains train/ and test/)")
    p.add_argument("--dst", required=True, type=Path,
                   help="Output root; created. id_xxxx structure is mirrored.")
    p.add_argument("--mode", choices=("link", "copy", "move"), default="link",
                   help="link (default, symlinks), copy, or move")
    p.add_argument("--market-mode", choices=("full", "cam"), default="full",
                   help="full=keep cXsY as camera (default, user spec); "
                        "cam=collapse sequences so cXsY share camera cX")
    p.add_argument("--dry-run", action="store_true",
                   help="Analyse and report only; write nothing.")
    args = p.parse_args()

    if not (args.src / "train").is_dir():
        sys.exit(f"error: {args.src}/train not found")

    print(f"Scanning {args.src} ...")
    records, token_counter, skipped = collect(args.src, args.market_mode)
    print(f"  images with a camera : {len(records)}")
    print(f"  skipped              : {len(skipped)}")

    # Global, deterministic token -> int map (sorted for reproducibility).
    tokens_sorted = sorted(token_counter)
    token_to_camid = {tok: i for i, tok in enumerate(tokens_sorted)}
    print(f"  distinct cameras     : {len(token_to_camid)}")

    # Pattern + per-camera distribution summary.
    by_pattern = Counter(r["pattern"] for r in records)
    print("  by pattern:")
    for k, v in by_pattern.most_common():
        print(f"    {k:12s}: {v:7d} ({100*v/len(records):.2f}%)")

    if skipped:
        print("  first skipped files:")
        for path, why in skipped[:10]:
            print(f"    - {path}  ({why})")

    if args.dry_run:
        print("\n[dry-run] no files written.")
        return

    args.dst.mkdir(parents=True, exist_ok=True)
    with open(args.dst / "camera_map.json", "w", encoding="utf-8") as fh:
        json.dump(token_to_camid, fh, indent=2, sort_keys=True)

    # Per-identity sequence counter so canonical names never collide.
    seq_counter: dict = defaultdict(int)
    manifest_path = args.dst / "manifest.csv"
    n_written = 0
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["new_path", "split", "pid", "camid", "token",
                         "pattern", "original_path"])
        for rec in records:
            camid = token_to_camid[rec["token"]]
            key = (rec["split"], rec["folder"])
            seq = seq_counter[key]
            seq_counter[key] += 1
            out_path = materialize(args.dst, rec, camid, seq, args.mode)
            writer.writerow([str(out_path), rec["split"], rec["pid"], camid,
                             rec["token"], rec["pattern"], str(rec["original"])])
            n_written += 1
            if n_written % 20000 == 0:
                print(f"    ... {n_written} files")

    print(f"\nDone. {n_written} files -> {args.dst.resolve()}  (mode={args.mode})")
    print(f"  camera_map.json : {args.dst / 'camera_map.json'}")
    print(f"  manifest.csv    : {manifest_path}")


if __name__ == "__main__":
    main()
