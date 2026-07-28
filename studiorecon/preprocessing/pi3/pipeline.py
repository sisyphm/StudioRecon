"""Refactored Pi3 reconstruction pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import torch

from studiorecon.preprocessing.pi3.exports import (
    export_background_to_colmap,
    filter_background_points,
    resize_to_gen3c_resolution,
    save_depth_maps,
    save_eval_cameras,
    save_gen3c_npz,
    write_background_ply,
)
from studiorecon.preprocessing.pi3.frames import load_human_masks, load_timestep_zero_with_pi3_loader
from studiorecon.preprocessing.pi3.inference import load_pi3_model, run_pi3_inference


def _default_pi3_root() -> Path:
    return Path(__file__).resolve().parents[3] / "third_party" / "Pi3"


def _first_image_size(images_path: Path) -> tuple[int, int]:
    for pattern in ("*.png", "*.jpg", "*.jpeg"):
        for image_path in sorted(images_path.glob(pattern)):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            height, width = image.shape[:2]
            return height, width
    raise FileNotFoundError(f"No readable images found in {images_path}")


def _training_slice(pi3_data: dict, num_train: int) -> dict:
    return {
        "points": pi3_data["points"][:num_train],
        "depth_maps": pi3_data["depth_maps"][:num_train],
        "masks": pi3_data["masks"][:num_train],
        "Ks": pi3_data["Ks"][:num_train],
        "w2cs": pi3_data["w2cs"][:num_train],
        "imgs": pi3_data["imgs"][:num_train],
        "pi3_size": pi3_data["pi3_size"],
    }


def run_pi3_reconstruction(
    composite_path: Path,
    num_views: int = 4,
    device: str = "cuda",
    pi3_root: Path | None = None,
    save_gen3c: bool = True,
    gen3c_target_size: tuple[int, int] = (704, 1280),
    gen3c_trajectory: bool = True,
    gen3c_num_per_pair: int = 119,
    gen3c_circular_path: bool = False,
    eval_views: list[int] | None = None,
):
    """Run Pi3 reconstruction and write StudioRecon preprocessing artifacts."""
    composite_path = Path(composite_path)
    images_path = composite_path / "images"
    if not images_path.exists():
        raise FileNotFoundError(f"Composite image directory not found: {images_path}")

    pi3_root = Path(pi3_root) if pi3_root else _default_pi3_root()
    train_view_indices = list(range(num_views))
    eval_view_indices = list(eval_views or [])
    all_view_indices = [*train_view_indices, *eval_view_indices]
    original_size = _first_image_size(images_path)

    print("=" * 80)
    print("Pi3 Reconstruction + Background Extraction + GEN3C Export")
    print("=" * 80)
    print(f"Composite path: {composite_path}")
    print(f"Pi3 root: {pi3_root}")
    print(f"Training views: {train_view_indices}")
    if eval_view_indices:
        print(f"Eval views: {eval_view_indices}")
    print(f"Original resolution: {original_size[1]}x{original_size[0]}")

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    print("\n[1] Loading Pi3 model")
    model = load_pi3_model(pi3_root, device)

    print("\n[2] Loading timestep-zero frames")
    images_all, pi3_size, frame_paths_all = load_timestep_zero_with_pi3_loader(
        images_path,
        pi3_root=pi3_root,
        num_views=num_views,
        view_indices=all_view_indices,
    )

    print("\n[3] Running Pi3 inference")
    pi3_data_all = run_pi3_inference(model, images_all, device, dtype)
    num_train = len(train_view_indices)
    pi3_data = _training_slice(pi3_data_all, num_train)
    frame_paths = frame_paths_all[:num_train]

    print("\n[4] Loading human masks")
    human_masks = load_human_masks(composite_path, frame_paths, pi3_size)
    human_pixels = human_masks.sum().item()
    print(f"  human pixels: {human_pixels:,} / {human_masks.numel():,}")

    print("\n[5] Saving depth maps")
    save_depth_maps(pi3_data, human_masks, composite_path, frame_paths, original_size)

    print("\n[6] Extracting background points")
    background_data = filter_background_points(pi3_data["points"], pi3_data["imgs"], pi3_data["masks"], human_masks)
    num_background = len(background_data["xyz"])
    num_confident = pi3_data["masks"].sum().item()
    print(f"  background points: {num_background:,} / {num_confident:,}")

    print("\n[7] Exporting background PLY and COLMAP")
    ply_path = composite_path / "point_clouds" / "background.ply"
    write_background_ply(ply_path, background_data["xyz"], background_data["rgb"])
    reconstruction = export_background_to_colmap(background_data, pi3_data, composite_path, frame_paths, original_size)

    if save_gen3c:
        print("\n[8] Saving GEN3C input")
        gen3c_npz_path = composite_path / "gen3c_input.npz"
        save_gen3c_npz(
            pi3_data,
            gen3c_npz_path,
            target_size=gen3c_target_size,
            generate_trajectory=gen3c_trajectory,
            num_per_pair=gen3c_num_per_pair,
            circular_path=gen3c_circular_path,
        )

        print("\n[9] Matching composite resolution to GEN3C")
        resize_to_gen3c_resolution(composite_path, original_size, gen3c_target_size, num_views=num_views)

    if eval_view_indices:
        print("\n[10] Saving eval cameras")
        save_eval_cameras(
            pi3_data_all,
            composite_path,
            eval_view_indices=eval_view_indices,
            all_view_indices=all_view_indices,
            target_size=gen3c_target_size,
        )

    print("\nPi3 reconstruction complete")
    return reconstruction
