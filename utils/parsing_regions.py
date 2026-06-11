"""Utilities for merging human parsing labels into CC-ReID regions.

The default mapping follows common CIHP / SCHP 20-class parsing labels.
These helpers only read parsing label maps, merge regions, and create
visualization masks; they do not depend on model or training code.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Iterable, Mapping

import numpy as np
from PIL import Image

try:
    import torch
except (ImportError, OSError):  # pragma: no cover - torch is optional for this utility.
    torch = None


CIHP_SCHP_LABELS = {
    0: "Background",
    1: "Hat",
    2: "Hair",
    3: "Glove",
    4: "Sunglasses",
    5: "Upper-clothes",
    6: "Dress",
    7: "Coat",
    8: "Socks",
    9: "Pants",
    10: "Jumpsuits",
    11: "Scarf",
    12: "Skirt",
    13: "Face",
    14: "Left-arm",
    15: "Right-arm",
    16: "Left-leg",
    17: "Right-leg",
    18: "Left-shoe",
    19: "Right-shoe",
}

# Default region merge for CC-ReID experiments:
# - face only uses the face label.
# - hair is kept as an independent region for later hairstyle-shortcut analysis.
# - torso merges upper-clothes, dress, coat, and jumpsuits; this contains clothing
#   cues but also preserves upper-body structure.
# - limbs merges arms and legs. The first version does not include pants or shoes.
# - If limbs are too small later, try adding pants: [9, 14, 15, 16, 17].
PARSING_REGION_LABELS = {
    "face": [13],
    "hair": [2],
    "torso": [5, 6, 7, 10],
    "limbs": [14, 15, 16, 17],
}

REGION_LABEL_IDS = {
    "background": 0,
    "face": 1,
    "hair": 2,
    "torso": 3,
    "limbs": 4,
}

REGION_COLORS = {
    0: (0, 0, 0),        # background: black
    1: (255, 0, 0),      # face: red
    2: (255, 255, 0),    # hair: yellow
    3: (0, 0, 255),      # torso: blue
    4: (0, 255, 0),      # limbs: green
}


def _is_torch_tensor(value) -> bool:
    return torch is not None and torch.is_tensor(value)


def load_parsing_mask(mask_path: str | Path):
    """Load a single-channel parsing label map as a numpy array.

    The returned array keeps raw label indices. No RGB normalization or value
    scaling is applied. Palette / grayscale PNG label maps are read directly.
    If an RGB image is encountered, the first channel is used and a warning is
    printed because color visualization maps may not preserve label IDs.
    """

    mask_path = Path(mask_path)
    image = Image.open(mask_path)
    mask = np.array(image)

    if mask.ndim == 3:
        warnings.warn(
            f"{mask_path} was read as an RGB parsing mask; using the first "
            "channel as label IDs. Verify that this file is not a colorized "
            "visualization.",
            RuntimeWarning,
        )
        mask = mask[:, :, 0]

    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D parsing label map, got shape {mask.shape}")

    return mask


def _normalize_mask_shape(parsing_mask):
    """Return normalized mask, input kind, and whether input was torch."""

    is_torch = _is_torch_tensor(parsing_mask)
    mask = parsing_mask

    if is_torch:
        ndim = mask.dim()
    else:
        mask = np.asarray(mask)
        ndim = mask.ndim

    if ndim == 2:
        return mask, "single_hw", is_torch

    if ndim == 3:
        # Ambiguous [1, H, W] is treated as one single-channel image.
        if mask.shape[0] == 1:
            return mask, "single_chw", is_torch
        return mask, "batch_bhw", is_torch

    if ndim == 4:
        if mask.shape[1] != 1:
            raise ValueError(f"Expected shape [B, 1, H, W], got {tuple(mask.shape)}")
        return mask, "batch_b1hw", is_torch

    raise ValueError(
        "parsing_mask must have shape [H, W], [1, H, W], [B, H, W], "
        f"or [B, 1, H, W], got {tuple(mask.shape)}"
    )


def _isin(mask, labels: Iterable[int], is_torch: bool):
    labels = list(labels)
    if is_torch:
        label_tensor = torch.as_tensor(labels, device=mask.device, dtype=mask.dtype)
        if hasattr(torch, "isin"):
            return torch.isin(mask, label_tensor)
        result = torch.zeros_like(mask, dtype=torch.bool)
        for label in labels:
            result |= mask == label
        return result
    return np.isin(mask, labels)


def _to_binary(mask_bool, is_torch: bool):
    if is_torch:
        return mask_bool.to(dtype=torch.uint8)
    return mask_bool.astype(np.uint8)


def _add_batch_channel(mask, kind: str, is_torch: bool):
    if kind == "batch_bhw":
        return mask[:, None, :, :]
    return mask


def build_region_masks(parsing_mask, region_labels: Mapping[str, Iterable[int]] = PARSING_REGION_LABELS):
    """Build binary masks for face, hair, torso, and limbs.

    Supported input shapes:
    - [H, W]: returns each region as [H, W].
    - [1, H, W]: returns each region as [1, H, W].
    - [B, H, W] with B > 1: returns each region as [B, 1, H, W].
    - [B, 1, H, W]: returns each region as [B, 1, H, W].

    Output values are 0/1 and use the same backend as input: numpy in, numpy
    out; torch in, torch out.
    """

    mask, kind, is_torch = _normalize_mask_shape(parsing_mask)
    masks = {}
    for region, labels in region_labels.items():
        region_mask = _to_binary(_isin(mask, labels, is_torch), is_torch)
        masks[region] = _add_batch_channel(region_mask, kind, is_torch)
    return masks


def merge_region_masks_to_label(masks: Mapping[str, object]):
    """Merge region binary masks into one label map.

    Region label IDs:
    0 background / ignored, 1 face, 2 hair, 3 torso, 4 limbs.

    If masks overlap, later assignments override earlier ones with priority:
    face > hair > limbs > torso.
    """

    first_mask = next(iter(masks.values()))
    is_torch = _is_torch_tensor(first_mask)
    if is_torch:
        region_label = torch.zeros_like(first_mask, dtype=torch.uint8)
    else:
        region_label = np.zeros_like(np.asarray(first_mask), dtype=np.uint8)

    for region in ("torso", "limbs", "hair", "face"):
        if region not in masks:
            continue
        region_mask = masks[region] > 0
        region_label[region_mask] = REGION_LABEL_IDS[region]

    return region_label


def compute_region_area_ratios(masks: Mapping[str, object]):
    """Compute area ratios for each region relative to the whole image.

    For single-image masks, values are Python floats. For batched masks with
    shape [B, 1, H, W], values are numpy arrays or torch tensors of shape [B].
    These ratios can be used later as simple region visibility scores.
    """

    ratios = {}
    for region, mask in masks.items():
        is_torch = _is_torch_tensor(mask)
        if is_torch:
            values = mask.float()
            if values.dim() == 4:
                ratios[f"{region}_ratio"] = values.sum(dim=(1, 2, 3)) / float(values.shape[2] * values.shape[3])
            else:
                ratios[f"{region}_ratio"] = float(values.sum().item()) / float(values.numel())
        else:
            values = np.asarray(mask, dtype=np.float32)
            if values.ndim == 4:
                ratios[f"{region}_ratio"] = values.sum(axis=(1, 2, 3)) / float(values.shape[2] * values.shape[3])
            else:
                ratios[f"{region}_ratio"] = float(values.sum()) / float(values.size)
    return ratios


def colorize_region_label(region_label):
    """Convert a merged region label map to an RGB visualization image."""

    is_torch = _is_torch_tensor(region_label)
    if is_torch:
        label = region_label.detach().cpu().numpy()
    else:
        label = np.asarray(region_label)

    if label.ndim == 4:
        if label.shape[0] != 1 or label.shape[1] != 1:
            raise ValueError(f"Expected one label map for colorization, got shape {label.shape}")
        label = label[0, 0]
    elif label.ndim == 3:
        if label.shape[0] != 1:
            raise ValueError(f"Expected shape [1, H, W] for colorization, got {label.shape}")
        label = label[0]
    elif label.ndim != 2:
        raise ValueError(f"Expected a 2D label map, got shape {label.shape}")

    color = np.zeros((label.shape[0], label.shape[1], 3), dtype=np.uint8)
    for label_id, rgb in REGION_COLORS.items():
        color[label == label_id] = rgb
    return color
