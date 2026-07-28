"""Frame selection and mask loading for Pi3 reconstruction."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch


def select_timestep_zero_frames(
    composite_images_path: Path,
    num_views: int = 4,
    view_indices: list[int] | None = None,
) -> list[Path]:
    """Select the first frame from each requested view."""
    image_files = sorted(list(composite_images_path.glob("*.png")) + list(composite_images_path.glob("*.jpg")))
    if not image_files:
        raise FileNotFoundError(f"No images found in {composite_images_path}")

    video_groups: dict[str, list[tuple[int, Path]]] = {}
    for image_file in image_files:
        parts = image_file.stem.split("_")
        if len(parts) >= 3 and parts[0] == "view":
            video_id = f"{parts[0]}_{parts[1]}"
            frame_idx = int(parts[2])
        elif len(parts) >= 3:
            video_id = "_".join(parts[:2])
            frame_idx = int(parts[2])
        elif len(parts) == 2:
            video_id = parts[0]
            frame_idx = int(parts[1])
        else:
            video_id = f"video_{len(video_groups)}"
            frame_idx = 0

        video_groups.setdefault(video_id, []).append((frame_idx, image_file))

    target_indices = view_indices if view_indices is not None else list(range(num_views))
    sorted_video_ids = sorted(video_groups.keys())
    timestep_zero_frames: list[Path] = []

    for view_idx in target_indices:
        target_video_id = f"view_{view_idx}"
        if target_video_id not in video_groups:
            if view_idx < len(sorted_video_ids):
                target_video_id = sorted_video_ids[view_idx]
            else:
                raise ValueError(f"View index {view_idx} not found in {composite_images_path}")

        frames = sorted(video_groups[target_video_id], key=lambda item: item[0])
        if frames:
            timestep_zero_frames.append(frames[0][1])

    if len(timestep_zero_frames) < len(target_indices):
        raise ValueError(f"Expected {len(target_indices)} views but found only {len(timestep_zero_frames)}")

    return timestep_zero_frames


def load_timestep_zero_with_pi3_loader(
    composite_images_path: Path,
    pi3_root: Path,
    num_views: int = 4,
    view_indices: list[int] | None = None,
):
    """Load timestep-zero frames using Pi3's own preprocessing code."""
    import sys

    if not pi3_root.exists():
        raise FileNotFoundError(f"Pi3 root not found: {pi3_root}")
    sys.path.insert(0, str(pi3_root))
    from pi3.utils.basic import load_images_as_tensor

    frame_paths = select_timestep_zero_frames(composite_images_path, num_views, view_indices)
    print("[Pi3] Timestep-0 frames selected:")
    for idx, frame_path in enumerate(frame_paths):
        actual_view_idx = view_indices[idx] if view_indices else idx
        print(f"  view_{actual_view_idx}: {frame_path.name}")

    temp_dir = Path(tempfile.mkdtemp(prefix="studiorecon-pi3-"))
    try:
        for view_idx, source_path in enumerate(frame_paths):
            shutil.copy2(source_path, temp_dir / f"view_{view_idx:04d}{source_path.suffix}")
        images = load_images_as_tensor(str(temp_dir), interval=1)
        height, width = images.shape[2:4]
        print(f"[Pi3] Loaded {len(frame_paths)} images at {width}x{height}")
        return images, (height, width), frame_paths
    finally:
        shutil.rmtree(temp_dir)


def load_human_masks(composite_path: Path, frame_paths: list[Path], pi3_size: tuple[int, int]) -> torch.Tensor:
    """Load and dilate human masks at Pi3 inference resolution."""
    human_mask_dir = composite_path / "human_masks"
    height, width = pi3_size
    if not human_mask_dir.exists():
        print(f"[Pi3] Human masks not found at {human_mask_dir}; treating all pixels as background")
        return torch.zeros(len(frame_paths), height, width, dtype=torch.bool)

    masks = []
    for frame_path in frame_paths:
        mask = None
        for mask_path in (
            human_mask_dir / f"{frame_path.stem}.png",
            human_mask_dir / f"{frame_path.stem}.jpg",
            human_mask_dir / f"{frame_path.stem}.png.png",
        ):
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                break

        if mask is None:
            print(f"[Pi3] Mask not found for {frame_path.name}; using an empty mask")
            mask = np.zeros((height, width), dtype=np.uint8)

        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        masks.append(torch.from_numpy(mask > 0))

    stacked = torch.stack(masks, dim=0)
    print("[Pi3] Applying human-mask dilation with kernel 21")
    dilated = torch.nn.functional.max_pool2d(stacked.float().unsqueeze(1), kernel_size=21, stride=1, padding=10)
    return dilated.squeeze(1) > 0.5
