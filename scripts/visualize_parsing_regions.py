"""Visualize merged CC-ReID parsing regions from CIHP / SCHP label maps."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.parsing_regions import (
    PARSING_REGION_LABELS,
    build_region_masks,
    colorize_region_label,
    compute_region_area_ratios,
    load_parsing_mask,
    merge_region_masks_to_label,
)


DEFAULT_EXTS = (".png", ".jpg", ".jpeg")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge human parsing masks into face/hair/torso/limbs regions and visualize them."
    )
    parser.add_argument("--parsing-dir", required=True, type=Path, help="Directory containing parsing label maps.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for region visualizations.")
    parser.add_argument("--max-num", type=int, default=50, help="Maximum number of masks to process.")
    parser.add_argument("--save-binary", action="store_true", help="Save per-region binary masks.")
    parser.add_argument(
        "--exts",
        nargs="+",
        default=list(DEFAULT_EXTS),
        help="File extensions to scan. Default: .png .jpg .jpeg",
    )
    return parser.parse_args()


def collect_mask_paths(parsing_dir: Path, exts):
    normalized_exts = []
    for ext in exts:
        normalized_exts.append(ext.lower() if ext.startswith(".") else f".{ext.lower()}")

    paths = []
    for ext in normalized_exts:
        paths.extend(sorted(parsing_dir.glob(f"*{ext}")))
    return sorted(set(paths))


def ensure_output_dirs(output_dir: Path, save_binary: bool):
    (output_dir / "color").mkdir(parents=True, exist_ok=True)
    (output_dir / "merged_label").mkdir(parents=True, exist_ok=True)
    if save_binary:
        for region in PARSING_REGION_LABELS:
            (output_dir / "binary" / region).mkdir(parents=True, exist_ok=True)


def print_mask_diagnostics(mask_path: Path, parsing_mask, masks, ratios):
    unique_labels = np.unique(parsing_mask)
    print(f"{mask_path.name}: unique labels = {unique_labels.tolist()}")
    print(
        "  ratios: "
        + ", ".join(f"{name}={float(value):.6f}" for name, value in ratios.items())
    )

    empty_regions = [region for region, mask in masks.items() if np.asarray(mask).sum() == 0]
    if empty_regions:
        warnings.warn(
            f"{mask_path.name}: empty merged region(s): {', '.join(empty_regions)}",
            RuntimeWarning,
        )

    if sum(np.asarray(mask).sum() for mask in masks.values()) == 0:
        warnings.warn(
            f"{mask_path.name}: all face/hair/torso/limbs regions are empty. "
            "Check whether the parsing labels match CIHP / SCHP IDs.",
            RuntimeWarning,
        )


def save_outputs(mask_path: Path, output_dir: Path, masks, region_label, save_binary: bool):
    stem = mask_path.stem

    color = colorize_region_label(region_label)
    color_path = output_dir / "color" / f"{stem}_region.png"
    Image.fromarray(color).save(color_path)

    label = np.asarray(region_label, dtype=np.uint8)
    label_path = output_dir / "merged_label" / f"{stem}_region_label.png"
    Image.fromarray(label).save(label_path)

    if save_binary:
        for region, mask in masks.items():
            binary = (np.asarray(mask, dtype=np.uint8) * 255)
            binary_path = output_dir / "binary" / region / f"{stem}_{region}.png"
            Image.fromarray(binary).save(binary_path)

    return color_path, label_path


def process_one(mask_path: Path, output_dir: Path, save_binary: bool):
    parsing_mask = load_parsing_mask(mask_path)
    masks = build_region_masks(parsing_mask)
    region_label = merge_region_masks_to_label(masks)
    ratios = compute_region_area_ratios(masks)

    print_mask_diagnostics(mask_path, parsing_mask, masks, ratios)
    color_path, label_path = save_outputs(mask_path, output_dir, masks, region_label, save_binary)
    return color_path, label_path


def run_sanity_check(first_mask_path: Path, output_dir: Path, save_binary: bool):
    print(f"Sanity check with: {first_mask_path}")
    color_path, label_path = process_one(first_mask_path, output_dir, save_binary)
    if not color_path.exists():
        raise RuntimeError(f"Sanity check failed: missing {color_path}")
    if not label_path.exists():
        raise RuntimeError(f"Sanity check failed: missing {label_path}")
    print(f"Sanity check saved: {color_path}")


def main():
    args = parse_args()
    if not args.parsing_dir.exists():
        raise FileNotFoundError(f"Parsing directory does not exist: {args.parsing_dir}")

    ensure_output_dirs(args.output_dir, args.save_binary)
    mask_paths = collect_mask_paths(args.parsing_dir, args.exts)
    if not mask_paths:
        raise FileNotFoundError(
            f"No parsing masks found in {args.parsing_dir} with extensions {args.exts}"
        )

    max_num = args.max_num if args.max_num is not None and args.max_num > 0 else len(mask_paths)
    selected_paths = mask_paths[:max_num]

    run_sanity_check(selected_paths[0], args.output_dir, args.save_binary)
    for mask_path in selected_paths[1:]:
        process_one(mask_path, args.output_dir, args.save_binary)

    print(f"Processed {len(selected_paths)} parsing mask(s). Output: {args.output_dir}")


if __name__ == "__main__":
    main()
