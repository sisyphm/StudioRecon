"""Align per-frame monocular video depths to the Pi3 reconstruction scale."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def _ensure_deps() -> None:
    global cv2, np, torch, tqdm
    import cv2
    import numpy as np
    import torch
    from tqdm import tqdm


def compute_scale_and_shift(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``target = scale * prediction + shift`` independently for each frame."""
    prediction_flat = prediction.reshape(prediction.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    mask_flat = mask.reshape(mask.shape[0], -1)

    scales: list[float] = []
    shifts: list[float] = []
    for idx in range(prediction.shape[0]):
        pred_i = prediction_flat[idx][mask_flat[idx]]
        target_i = target_flat[idx][mask_flat[idx]]
        if len(pred_i) < 10:
            scales.append(1.0)
            shifts.append(0.0)
            continue
        design = np.vstack([pred_i, np.ones(len(pred_i))]).T
        solution, _, _, _ = np.linalg.lstsq(design, target_i, rcond=None)
        scales.append(float(solution[0]))
        shifts.append(float(solution[1]))

    return np.array(scales), np.array(shifts)


def _frame_paths(view_frames_dir: Path) -> list[Path]:
    frame_paths = sorted(list(view_frames_dir.glob("*.jpg")) + list(view_frames_dir.glob("*.jpeg")) + list(view_frames_dir.glob("*.png")))
    if not frame_paths:
        raise FileNotFoundError(f"No frames found in {view_frames_dir}")
    return frame_paths


def _load_moge_model(device: str):
    try:
        from moge.model.v2 import MoGeModel
    except ImportError as exc:
        raise ImportError("Depth alignment requires MoGe. Install the MoGe dependency in the StudioRecon environment.") from exc
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(device)
    model.eval()
    return model


def generate_monocular_depths(image_paths: list[Path], output_dir: Path, device: str) -> None:
    """Generate MoGe monocular depth maps for all frames."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model = _load_moge_model(device)

    for image_path in tqdm(image_paths, desc="MoGe inference"):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.tensor(image / 255, dtype=torch.float32, device=device).permute(2, 0, 1)
        with torch.no_grad():
            prediction = model.infer(tensor)
        depth = prediction["depth"].unsqueeze(-1).detach().cpu().numpy()
        np.save(output_dir / f"{image_path.stem}.npy", depth)


def _reference_depth_path(composite_dir: Path, view: str) -> Path:
    """Find the first available COLMAP sparse depth reference for a view."""
    depth_root = composite_dir / "depths"
    for directory in (depth_root / "colmap_sparse", depth_root / "sfm_depths"):
        matches = sorted(directory.glob(f"{view}_*.npy")) if directory.exists() else []
        if matches:
            return matches[0]
    _write_colmap_sparse_depths(composite_dir, depth_root / "colmap_sparse")
    matches = sorted((depth_root / "colmap_sparse").glob(f"{view}_*.npy"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No reference depth found for {view} under {depth_root}")


def _write_colmap_sparse_depths(composite_dir: Path, output_dir: Path) -> None:
    """Rasterize sparse COLMAP points as depth maps for MoGe scale alignment."""
    try:
        import pycolmap
    except ImportError as exc:
        raise ImportError("Depth alignment requires pycolmap to build COLMAP sparse depth references.") from exc

    sparse_dir = composite_dir / "undistorted" / "sparse" / "0"
    if not sparse_dir.exists():
        raise FileNotFoundError(f"Missing COLMAP sparse reconstruction: {sparse_dir}")

    reconstruction = pycolmap.Reconstruction(str(sparse_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    for image in reconstruction.images.values():
        camera = reconstruction.cameras[image.camera_id]
        depth_map = np.zeros((camera.height, camera.width), dtype=np.float32)
        world_to_camera = image.cam_from_world.matrix()

        for point2d in image.points2D:
            if not point2d.has_point3D():
                continue
            x, y = point2d.xy
            u, v = int(x), int(y)
            if u < 0 or u >= camera.width or v < 0 or v >= camera.height:
                continue
            point3d = reconstruction.points3D[point2d.point3D_id]
            depth = (world_to_camera[:3, :3] @ point3d.xyz)[2] + world_to_camera[:3, 3][2]
            if 0.001 <= depth <= 2000:
                depth_map[v, u] = depth

        np.save(output_dir / f"{Path(image.name).stem}.npy", depth_map)
    print(f"Saved COLMAP sparse depth references to {output_dir}")


def _load_reference_depth(reference_depth_path: Path) -> np.ndarray:
    reference = np.load(reference_depth_path).astype(np.float32)
    if reference.ndim == 2:
        reference = reference[..., np.newaxis]
    return reference


def _load_monocular_stack(frame_paths: list[Path], mono_depth_dir: Path) -> np.ndarray:
    depths = []
    for frame_path in tqdm(frame_paths, desc="Loading MoGe depths"):
        mono_path = mono_depth_dir / f"{frame_path.stem}.npy"
        if not mono_path.exists():
            raise FileNotFoundError(f"Monocular depth not found: {mono_path}")
        depths.append(np.load(mono_path).astype(np.float32))
    return np.stack(depths, axis=0)


def _output_name(view: str, frame_name: str) -> str:
    if frame_name.startswith(f"{view}_"):
        return f"{frame_name}.npy"
    return f"{view}_{frame_name}.npy"


def _write_visualization(
    aligned_depths: np.ndarray,
    reference_depths: np.ndarray,
    mono_masks: np.ndarray,
    output_dir: Path,
    view: str,
) -> None:
    try:
        import open3d as o3d
    except ImportError:
        print("open3d is not installed; skipping depth visualization")
        return

    aligned_map = aligned_depths[0, :, :, 0]
    reference_map = reference_depths[0, :, :, 0]
    mono_mask = mono_masks[0, :, :, 0]
    height, width = aligned_map.shape
    diagonal = np.sqrt(height**2 + width**2)
    depth_range = aligned_map[mono_mask].max() - aligned_map[mono_mask].min()
    scale = (diagonal * 0.5) / depth_range if depth_range > 0 else 100.0

    x_coords, y_coords = np.meshgrid(np.arange(width), np.arange(height))
    x_flat = x_coords.flatten()
    y_flat = y_coords.flatten()
    z_flat = aligned_map.flatten() * scale
    mask_flat = mono_mask.flatten()
    points_aligned = np.vstack((x_flat[mask_flat], y_flat[mask_flat], z_flat[mask_flat])).T
    z_valid = z_flat[mask_flat]
    z_normalized = (z_valid - z_valid.min()) / (z_valid.max() - z_valid.min() + 1e-8)
    gray_values = 1.0 - (0.8 * z_normalized)
    colors_aligned = np.column_stack((gray_values, gray_values, gray_values))

    sparse_indices = np.nonzero(reference_map)
    points_reference = np.vstack((sparse_indices[1], sparse_indices[0], reference_map[sparse_indices] * scale)).T
    colors_reference = np.tile([0, 1, 0], (points_reference.shape[0], 1))

    points = np.vstack((points_aligned, points_reference))
    colors = np.vstack((colors_aligned, colors_reference))
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)
    point_cloud.colors = o3d.utility.Vector3dVector(colors)

    viz_dir = output_dir / "visualization"
    viz_dir.mkdir(exist_ok=True)
    ply_path = viz_dir / f"aligned_result_{view}.ply"
    o3d.io.write_point_cloud(str(ply_path), point_cloud)
    print(f"Saved depth visualization to {ply_path}")


def align_depths_to_reference(
    view_frames_dir: Path,
    reference_depth_path: Path,
    output_dir: Path,
    view: str,
    device: str = "cuda:0",
    visualize: bool = False,
) -> None:
    """Generate MoGe depths and align every frame to the first COLMAP sparse-depth reference."""
    _ensure_deps()
    frame_paths = _frame_paths(view_frames_dir)
    reference_depth = _load_reference_depth(reference_depth_path)
    target_height, target_width = reference_depth.shape[:2]
    print(f"Aligning {len(frame_paths)} frames for {view} to COLMAP reference {reference_depth_path.name} at {target_width}x{target_height}")

    mono_depth_dir = output_dir.parent / f"mono_depths_temp_{view}"
    try:
        generate_monocular_depths(frame_paths, mono_depth_dir, device)
        mono_depths = _load_monocular_stack(frame_paths, mono_depth_dir)

        if mono_depths.shape[1:3] != (target_height, target_width):
            resized = []
            for depth in mono_depths:
                resized_depth = cv2.resize(depth[..., 0], (target_width, target_height), interpolation=cv2.INTER_LINEAR)
                resized.append(resized_depth[..., np.newaxis])
            mono_depths = np.stack(resized, axis=0)

        reference_depths = np.zeros_like(mono_depths)
        reference_depths[0] = reference_depth
        mono_masks = np.isfinite(mono_depths)
        mono_depths = np.where(mono_masks, mono_depths, 0.0)
        valid_masks = (reference_depths > 1e-4) & (reference_depths < 1e4) & mono_masks

        scales, shifts = compute_scale_and_shift(mono_depths, reference_depths, valid_masks)
        first_scale = scales[0]
        first_shift = shifts[0]
        print(f"Depth scale={first_scale:.6f}, shift={first_shift:.6f}")

        scales = np.full_like(scales, first_scale)[..., np.newaxis, np.newaxis, np.newaxis]
        shifts = np.full_like(shifts, first_shift)[..., np.newaxis, np.newaxis, np.newaxis]
        aligned_depths = scales * mono_depths + shifts
        if valid_masks.any():
            error = np.mean((aligned_depths[valid_masks] - reference_depths[valid_masks]) ** 2)
            print(f"Reference-frame alignment MSE: {error:.6f}")
        aligned_depths = np.where(mono_masks, aligned_depths, 1e2)

        output_dir.mkdir(parents=True, exist_ok=True)
        for idx, frame_path in enumerate(tqdm(frame_paths, desc="Saving aligned depths")):
            np.save(output_dir / _output_name(view, frame_path.stem), aligned_depths[idx])

        if visualize:
            _write_visualization(aligned_depths, reference_depths, mono_masks, output_dir, view)

        print(f"Saved aligned depths to {output_dir}")
    finally:
        shutil.rmtree(mono_depth_dir, ignore_errors=True)


def run(scene_data: Path, scene_work: Path, view: str, gpu: int = 0, visualize: bool = False) -> None:
    _ensure_deps()
    composite_dir = scene_work / "composite"
    view_frames_dir = scene_work / "pose" / "per_view" / view / "frames"
    if not view_frames_dir.exists():
        fallback = scene_data / "video" / view
        view_frames_dir = fallback if fallback.exists() else view_frames_dir

    reference_depth_path = _reference_depth_path(composite_dir, view)
    output_dir = composite_dir / "depths" / "aligned"
    align_depths_to_reference(
        view_frames_dir=view_frames_dir,
        reference_depth_path=reference_depth_path,
        output_dir=output_dir,
        view=view,
        device=f"cuda:{gpu}" if torch.cuda.is_available() else "cpu",
        visualize=visualize,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-data", type=Path, required=True)
    parser.add_argument("--scene-work", type=Path, required=True)
    parser.add_argument("--view", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args(argv)
    run(args.scene_data, args.scene_work, args.view, args.gpu, args.visualize)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
