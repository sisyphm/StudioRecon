"""Output writers for Pi3 reconstruction artifacts."""

from __future__ import annotations

from pathlib import Path

import cv2
import json
import numpy as np
import torch

from studiorecon.colmap.export import rename_and_rescale, res_to_pycolmap
from studiorecon.preprocessing.pi3.trajectory import interpolate_cameras


def filter_background_points(
    points: torch.Tensor,
    images: torch.Tensor,
    pi3_masks: torch.Tensor,
    human_masks: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Extract confident non-human points with RGB and 2D frame coordinates."""
    human_masks = human_masks.to(pi3_masks.device)
    background_mask = pi3_masks & (~human_masks)

    xyz = points[background_mask].cpu().numpy()
    rgb = images.permute(0, 2, 3, 1)[background_mask].cpu().numpy()
    rgb = (rgb * 255).astype(np.uint8)

    xyf_list = []
    for view_idx in range(points.shape[0]):
        y_coords, x_coords = torch.where(background_mask[view_idx])
        frame_indices = torch.full_like(x_coords, view_idx, dtype=torch.float32)
        xyf_list.append(torch.stack([x_coords.float(), y_coords.float(), frame_indices], dim=1).cpu().numpy())

    return {"xyz": xyz, "rgb": rgb, "xyf": np.concatenate(xyf_list, axis=0)}


def write_background_ply(output_path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Write a colored background point cloud."""
    try:
        from plyfile import PlyData, PlyElement
    except ImportError as exc:
        raise ImportError("Pi3 background export requires plyfile. Install StudioRecon preprocessing dependencies.") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.empty(
        len(xyz),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("nx", "f4"),
            ("ny", "f4"),
            ("nz", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertices["x"] = xyz[:, 0]
    vertices["y"] = xyz[:, 1]
    vertices["z"] = xyz[:, 2]
    vertices["nx"] = 0
    vertices["ny"] = 0
    vertices["nz"] = 0
    vertices["red"] = rgb[:, 0]
    vertices["green"] = rgb[:, 1]
    vertices["blue"] = rgb[:, 2]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(output_path))


def export_background_to_colmap(
    background_data: dict[str, np.ndarray],
    pi3_data: dict,
    composite_path: Path,
    frame_paths: list[Path],
    original_size: tuple[int, int],
):
    """Export the background reconstruction in COLMAP sparse format."""
    intrinsics = pi3_data["Ks"].cpu().numpy()
    w2cs = pi3_data["w2cs"]
    pi3_height, pi3_width = pi3_data["pi3_size"]
    c2ws = torch.linalg.inv(w2cs).cpu().numpy()

    reconstruction = res_to_pycolmap(
        background_data["xyz"],
        background_data["xyf"],
        background_data["rgb"],
        c2ws,
        intrinsics,
        (pi3_width, pi3_height),
        shared_camera=False,
    )

    original_height, original_width = original_size
    original_coords = np.stack([np.array([0.0, 0.0, original_width, original_height])] * len(frame_paths), axis=0)
    reconstruction = rename_and_rescale(
        reconstruction,
        frame_paths,
        original_coords,
        (pi3_width, pi3_height),
        shift_point2d_to_original_res=True,
        shared_camera=False,
    )

    sparse_dir = composite_path / "undistorted" / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    reconstruction.write(str(sparse_dir))
    print(f"  saved COLMAP reconstruction to {sparse_dir}")
    return reconstruction


def save_depth_maps(
    pi3_data: dict,
    human_masks: torch.Tensor,
    composite_path: Path,
    frame_paths: list[Path],
    original_size: tuple[int, int],
) -> None:
    """Save Pi3 metric scene depths for the sparse training keyframes."""
    original_height, original_width = original_size
    depth_root = composite_path / "depths"
    pi3_dir = depth_root / "pi3"
    pi3_dir.mkdir(parents=True, exist_ok=True)

    for idx, frame_path in enumerate(frame_paths):
        depth_pi3 = pi3_data["depth_maps"][idx].cpu().numpy()
        depth_full = cv2.resize(depth_pi3, (original_width, original_height), interpolation=cv2.INTER_LINEAR)
        np.save(pi3_dir / f"{frame_path.stem}.npy", depth_full)

    print(f"  saved depth maps for {len(frame_paths)} frames to {depth_root}")


def save_gen3c_npz(
    pi3_data: dict,
    output_path: Path,
    target_size: tuple[int, int] = (704, 1280),
    generate_trajectory: bool = True,
    num_per_pair: int = 119,
    circular_path: bool = False,
) -> None:
    """Save GEN3C keyframes and optional interpolated trajectory."""
    images = pi3_data["imgs"]
    depth_maps = pi3_data["depth_maps"]
    masks = pi3_data["masks"]
    intrinsics = pi3_data["Ks"]
    w2cs = pi3_data["w2cs"]
    pi3_height, pi3_width = pi3_data["pi3_size"]
    target_height, target_width = target_size

    images_resized = torch.nn.functional.interpolate(
        images.float(), size=(target_height, target_width), mode="bilinear", align_corners=False
    ).type(images.dtype)
    depths_resized = torch.nn.functional.interpolate(
        depth_maps.unsqueeze(1).float(), size=(target_height, target_width), mode="bilinear", align_corners=False
    ).type(depth_maps.dtype)
    masks_resized = torch.nn.functional.interpolate(
        masks.unsqueeze(1).float(), size=(target_height, target_width), mode="bilinear", align_corners=False
    ).type(masks.dtype)
    masks_resized = torch.ones_like(masks_resized)

    scale_x = target_width / pi3_width
    scale_y = target_height / pi3_height
    intrinsics_scaled = intrinsics.clone()
    intrinsics_scaled[:, 0, 0] *= scale_x
    intrinsics_scaled[:, 1, 1] *= scale_y
    intrinsics_scaled[:, 0, 2] *= scale_x
    intrinsics_scaled[:, 1, 2] *= scale_y

    results = {
        "images_key_frames": (images_resized * 2.0 - 1.0).unsqueeze(0).cpu().numpy().astype(np.float32),
        "depth_key_frames": depths_resized.unsqueeze(0).cpu().numpy().astype(np.float32),
        "mask_key_frames": masks_resized.unsqueeze(0).cpu().numpy().astype(np.float32),
        "K_key_frames": intrinsics_scaled.cpu().numpy().astype(np.float32),
        "w2cs_key_frames": w2cs.cpu().numpy().astype(np.float32),
    }

    if generate_trajectory:
        w2cs_all, intrinsics_all, sorted_indices = interpolate_cameras(
            w2cs,
            intrinsics_scaled,
            num_per_pair=num_per_pair,
            loop=True,
            circular_path=circular_path,
        )
        order = sorted_indices.cpu().numpy()
        results["w2cs_all"] = w2cs_all.cpu().numpy().astype(np.float32)
        results["Ks_all"] = intrinsics_all.cpu().numpy().astype(np.float32)
        results["images_key_frames"] = results["images_key_frames"][:, order]
        results["depth_key_frames"] = results["depth_key_frames"][:, order]
        results["mask_key_frames"] = results["mask_key_frames"][:, order]
        results["K_key_frames"] = results["K_key_frames"][order]
        results["w2cs_key_frames"] = results["w2cs_key_frames"][order]
        print(f"  generated GEN3C trajectory with {len(w2cs_all)} frames")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **results)
    print(f"  saved GEN3C input to {output_path}")


def save_eval_cameras(
    pi3_data: dict,
    composite_path: Path,
    eval_view_indices: list[int],
    all_view_indices: list[int],
    target_size: tuple[int, int],
) -> Path:
    """Save held-out evaluation camera poses in the original pipeline format."""
    target_height, target_width = target_size
    pi3_height, pi3_width = pi3_data["pi3_size"]
    scale_x = target_width / pi3_width
    scale_y = target_height / pi3_height

    intrinsics = pi3_data["Ks"].cpu().numpy()
    w2cs = pi3_data["w2cs"].cpu().numpy()
    c2ws = np.linalg.inv(w2cs)

    cameras = {}
    for eval_view_idx in eval_view_indices:
        try:
            position = all_view_indices.index(eval_view_idx)
        except ValueError:
            print(f"  warning: eval view {eval_view_idx} was not processed by Pi3; skipping")
            continue

        intrinsic = intrinsics[position].copy()
        intrinsic[0, 0] *= scale_x
        intrinsic[1, 1] *= scale_y
        intrinsic[0, 2] *= scale_x
        intrinsic[1, 2] *= scale_y

        cameras[f"view_{eval_view_idx}"] = {
            "K": intrinsic.tolist(),
            "c2w": c2ws[position].tolist(),
            "w2c": w2cs[position].tolist(),
            "width": target_width,
            "height": target_height,
            "view_index": eval_view_idx,
        }

    output_path = composite_path / "eval_cameras.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(cameras, handle, indent=2)
    print(f"  saved {len(cameras)} eval cameras to {output_path}")
    return output_path


def resize_to_gen3c_resolution(
    composite_path: Path,
    original_size: tuple[int, int],
    gen3c_size: tuple[int, int],
    num_views: int = 4,
) -> None:
    """Resize composite assets and COLMAP intrinsics to the GEN3C resolution."""
    try:
        import pycolmap
    except ImportError as exc:
        raise ImportError("Pi3 resolution matching requires pycolmap.") from exc

    original_height, original_width = original_size
    gen3c_height, gen3c_width = gen3c_size
    scale_x = gen3c_width / original_width
    scale_y = gen3c_height / original_height

    composite_images_path = composite_path / "images"
    image_files = sorted(list(composite_images_path.glob("*.jpg")) + list(composite_images_path.glob("*.png")))
    training_image_files = [path for path in image_files if any(path.name.startswith(f"view_{idx}_") for idx in range(num_views))]
    for image_path in training_image_files:
        image = cv2.imread(str(image_path))
        cv2.imwrite(str(image_path), cv2.resize(image, (gen3c_width, gen3c_height), interpolation=cv2.INTER_LINEAR))

    for mask_dir in (composite_path / "human_masks",):
        if not mask_dir.exists():
            continue
        for mask_path in sorted(list(mask_dir.glob("*.png")) + list(mask_dir.glob("*.jpg"))):
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(str(mask_path), cv2.resize(mask, (gen3c_width, gen3c_height), interpolation=cv2.INTER_NEAREST))

    for depth_dir in (
        composite_path / "depths" / "pi3",
        composite_path / "depths" / "colmap_sparse",
        composite_path / "depths" / "aligned",
    ):
        if not depth_dir.exists():
            continue
        for depth_path in sorted(depth_dir.glob("*.npy")):
            depth = np.load(str(depth_path))
            np.save(str(depth_path), cv2.resize(depth, (gen3c_width, gen3c_height), interpolation=cv2.INTER_LINEAR))

    sparse_dir = composite_path / "undistorted" / "sparse" / "0"
    reconstruction = pycolmap.Reconstruction(str(sparse_dir))
    for camera in reconstruction.cameras.values():
        params = camera.params.copy()
        params[0] *= scale_x
        params[1] *= scale_y
        params[2] *= scale_x
        params[3] *= scale_y
        camera.params = params
        camera.width = gen3c_width
        camera.height = gen3c_height
    reconstruction.write(str(sparse_dir))
    print(f"  resized training images, masks, depths, and COLMAP cameras to {gen3c_width}x{gen3c_height}")
