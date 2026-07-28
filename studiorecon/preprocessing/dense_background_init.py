"""Fuse GEN3C-derived background points into the Gaussian initializer."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    from plyfile import PlyData

    data = PlyData.read(str(path))
    vertex = data["vertex"]
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)
    rgb = np.stack([vertex["red"], vertex["green"], vertex["blue"]], axis=1).astype(np.uint8)
    return xyz, rgb


def _write_background_ply(output_path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    from plyfile import PlyData, PlyElement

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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_cameras(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"GEN3C cameras not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cameras = json.load(handle)
    if not isinstance(cameras, dict):
        raise ValueError(f"Expected dict camera JSON at {path}")
    return cameras


def _selected_frames(images_dir: Path, cameras: dict[str, dict[str, Any]], stride: int, max_views: int | None) -> list[Path]:
    frames = []
    for path in sorted(list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpg"))):
        if path.stem in cameras:
            frames.append(path)
    if not frames:
        raise FileNotFoundError(f"No GEN3C images with cameras found in {images_dir}")
    stride = max(1, stride)
    selected = frames[::stride]
    if max_views is not None:
        selected = selected[:max_views]
    return selected


def _load_images_with_pi3_loader(frame_paths: list[Path], pi3_root: Path):
    import sys

    if not pi3_root.exists():
        raise FileNotFoundError(f"Pi3 root not found: {pi3_root}")
    sys.path.insert(0, str(pi3_root))
    from pi3.utils.basic import load_images_as_tensor

    temp_dir = Path(tempfile.mkdtemp(prefix="studiorecon-gen3c-pi3-"))
    try:
        for idx, frame_path in enumerate(frame_paths):
            shutil.copy2(frame_path, temp_dir / f"{idx:05d}{frame_path.suffix}")
        images = load_images_as_tensor(str(temp_dir), interval=1)
        if len(images) != len(frame_paths):
            raise RuntimeError(f"Pi3 loaded {len(images)} images, expected {len(frame_paths)}")
        return images
    finally:
        shutil.rmtree(temp_dir)


def _scaled_intrinsic(camera: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    source_width = float(camera.get("width", camera["intrinsic"][0][2] * 2.0))
    source_height = float(camera.get("height", camera["intrinsic"][1][2] * 2.0))
    intrinsic = np.asarray(camera["intrinsic"], dtype=np.float32).copy()
    intrinsic[0, :] *= width / source_width
    intrinsic[1, :] *= height / source_height
    return intrinsic


def _camera_pose(camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    rotation = np.asarray(camera["rotation"], dtype=np.float32)
    translation = np.asarray(camera["translation"], dtype=np.float32).reshape(3)
    return rotation, translation


def _project_points(
    xyz: np.ndarray,
    intrinsic: np.ndarray,
    rotation_c2w: np.ndarray,
    camera_center: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = shape
    cam_xyz = (xyz - camera_center.reshape(1, 3)) @ rotation_c2w
    depth = cam_xyz[:, 2]
    valid = depth > 1e-6
    u = intrinsic[0, 0] * (cam_xyz[:, 0] / np.maximum(depth, 1e-6)) + intrinsic[0, 2]
    v = intrinsic[1, 1] * (cam_xyz[:, 1] / np.maximum(depth, 1e-6)) + intrinsic[1, 2]
    ui = np.rint(u).astype(np.int32)
    vi = np.rint(v).astype(np.int32)
    valid &= (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    return ui, vi, np.where(valid, depth, np.nan)


def _reference_depth_buffer(
    reference_xyz: np.ndarray,
    intrinsic: np.ndarray,
    rotation_c2w: np.ndarray,
    camera_center: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    height, width = shape
    ui, vi, depth = _project_points(reference_xyz, intrinsic, rotation_c2w, camera_center, shape)
    valid = np.isfinite(depth)
    buffer = np.full(height * width, np.inf, dtype=np.float32)
    flat = vi[valid] * width + ui[valid]
    np.minimum.at(buffer, flat, depth[valid].astype(np.float32))
    return buffer.reshape(height, width)


def _robust_depth_scale(reference_depth: np.ndarray, predicted_depth: np.ndarray, valid_mask: np.ndarray) -> tuple[float | None, int]:
    valid = valid_mask & np.isfinite(reference_depth) & np.isfinite(predicted_depth) & (reference_depth > 1e-6) & (predicted_depth > 1e-6)
    if int(valid.sum()) < 256:
        return None, int(valid.sum())
    ratios = reference_depth[valid] / predicted_depth[valid]
    ratios = ratios[np.isfinite(ratios)]
    ratios = ratios[(ratios > 0.05) & (ratios < 20.0)]
    if len(ratios) < 256:
        return None, int(len(ratios))
    lo, hi = np.percentile(ratios, [10, 90])
    trimmed = ratios[(ratios >= lo) & (ratios <= hi)]
    if len(trimmed) < 128:
        return None, int(len(trimmed))
    return float(np.median(trimmed)), int(len(trimmed))


def _load_human_mask(mask_dir: Path, frame_key: str, shape: tuple[int, int], dilation: int) -> np.ndarray:
    import cv2

    height, width = shape
    mask = None
    for suffix in (".png", ".jpg", ".jpeg"):
        mask_path = mask_dir / f"{frame_key}{suffix}"
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            break
    if mask is None:
        return np.zeros((height, width), dtype=bool)
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    human = mask > 0
    if dilation > 0:
        kernel = np.ones((dilation, dilation), dtype=np.uint8)
        human = cv2.dilate(human.astype(np.uint8), kernel, iterations=1) > 0
    return human


def _unproject_depth(
    depth: np.ndarray,
    image_rgb: np.ndarray,
    valid_mask: np.ndarray,
    intrinsic: np.ndarray,
    rotation_c2w: np.ndarray,
    camera_center: np.ndarray,
    max_points: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = depth.shape
    valid = valid_mask & np.isfinite(depth) & (depth > 1e-6)
    ys, xs = np.where(valid)
    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    if max_points > 0 and len(xs) > max_points:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(xs), size=max_points, replace=False)
        xs = xs[keep]
        ys = ys[keep]

    z = depth[ys, xs].astype(np.float32)
    x = (xs.astype(np.float32) - intrinsic[0, 2]) / intrinsic[0, 0] * z
    y = (ys.astype(np.float32) - intrinsic[1, 2]) / intrinsic[1, 1] * z
    cam_points = np.stack([x, y, z], axis=1)
    world = cam_points @ rotation_c2w.T + camera_center.reshape(1, 3)
    rgb = image_rgb[ys, xs]
    return world.astype(np.float32), rgb.astype(np.uint8)


def _voxel_first(xyz: np.ndarray, rgb: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    if voxel_size <= 0 or len(xyz) == 0:
        return xyz, rgb
    voxels = np.floor(xyz / voxel_size).astype(np.int64)
    _, keep = np.unique(voxels, axis=0, return_index=True)
    keep.sort()
    return xyz[keep], rgb[keep]


def _voxel_rows(voxels: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(voxels)
    return contiguous.view(np.dtype((np.void, contiguous.dtype.itemsize * contiguous.shape[1]))).reshape(-1)


def _keep_unoccupied_voxels(
    dense_xyz: np.ndarray,
    dense_rgb: np.ndarray,
    reference_xyz: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    if voxel_size <= 0 or len(dense_xyz) == 0 or len(reference_xyz) == 0:
        return dense_xyz, dense_rgb
    reference_voxels = np.floor(reference_xyz / voxel_size).astype(np.int64)
    dense_voxels = np.floor(dense_xyz / voxel_size).astype(np.int64)
    reference_rows = np.unique(_voxel_rows(reference_voxels))
    dense_rows = _voxel_rows(dense_voxels)
    keep = ~np.isin(dense_rows, reference_rows)
    return dense_xyz[keep], dense_rgb[keep]


def _cap_points(xyz: np.ndarray, rgb: np.ndarray, max_points: int, preserve_count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if max_points <= 0 or len(xyz) <= max_points:
        return xyz, rgb
    preserve_count = min(preserve_count, max_points, len(xyz))
    remaining = np.arange(preserve_count, len(xyz))
    want = max_points - preserve_count
    if want <= 0:
        return xyz[:max_points], rgb[:max_points]
    rng = np.random.default_rng(seed)
    keep_extra = rng.choice(remaining, size=min(want, len(remaining)), replace=False)
    keep = np.concatenate([np.arange(preserve_count), np.sort(keep_extra)])
    return xyz[keep], rgb[keep]


def run_dense_background_init(
    scene_work: Path,
    pi3_root: Path,
    device: str,
    sample_stride: int,
    max_views: int | None,
    batch_size: int,
    mask_dilation: int,
    max_points_per_view: int,
    voxel_size: float,
    max_total_points: int,
    seed: int,
) -> Path:
    composite_dir = scene_work / "composite"
    gen3c_dir = composite_dir / "gen3c_output"
    images_dir = gen3c_dir / "images"
    masks_dir = gen3c_dir / "masks"
    cameras_path = gen3c_dir / "cameras.json"
    point_cloud_dir = composite_dir / "point_clouds"
    original_ply = point_cloud_dir / "background.ply"
    compact_ply = point_cloud_dir / "background_original_compact.ply"
    dense_ply = point_cloud_dir / "background_gen3c_dense.ply"
    fused_ply = point_cloud_dir / "background_fused.ply"
    manifest_path = point_cloud_dir / "background_fused_manifest.json"

    if not original_ply.exists():
        raise FileNotFoundError(f"Original background PLY not found: {original_ply}")
    if not images_dir.exists():
        raise FileNotFoundError(f"GEN3C images not found: {images_dir}")
    if not masks_dir.exists():
        raise FileNotFoundError(f"GEN3C masks not found: {masks_dir}")

    cameras = _load_cameras(cameras_path)
    frame_paths = _selected_frames(images_dir, cameras, sample_stride, max_views)
    reference_xyz, reference_rgb = _read_ply(original_ply)
    compact_xyz, compact_rgb = _voxel_first(reference_xyz, reference_rgb, voxel_size)
    print(
        "[dense-background-init] Compacting original background: "
        f"{len(reference_xyz)} -> {len(compact_xyz)} points with voxel={voxel_size}"
    )

    import torch
    from studiorecon.preprocessing.pi3.inference import load_pi3_model, run_pi3_inference

    cuda_device = str(device).startswith("cuda") and torch.cuda.is_available()
    dtype = torch.bfloat16 if cuda_device and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    if not cuda_device:
        dtype = torch.float32
    model = load_pi3_model(pi3_root, device)

    dense_xyz_parts: list[np.ndarray] = []
    dense_rgb_parts: list[np.ndarray] = []
    records: list[dict[str, Any]] = []

    for batch_start in range(0, len(frame_paths), batch_size):
        batch_paths = frame_paths[batch_start : batch_start + batch_size]
        print(f"[dense-background-init] Pi3 batch {batch_start // batch_size + 1}: {len(batch_paths)} views")
        images = _load_images_with_pi3_loader(batch_paths, pi3_root)
        pi3_data = run_pi3_inference(model, images, device, dtype)
        depth_maps = pi3_data["depth_maps"].detach().float().cpu().numpy()
        confidence_masks = pi3_data["masks"].detach().cpu().numpy().astype(bool)
        image_rgbs = (pi3_data["imgs"].detach().cpu().permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)

        for local_idx, frame_path in enumerate(batch_paths):
            frame_key = frame_path.stem
            camera = cameras[frame_key]
            depth = depth_maps[local_idx]
            shape = depth.shape
            intrinsic = _scaled_intrinsic(camera, shape)
            rotation, center = _camera_pose(camera)
            reference_depth = _reference_depth_buffer(reference_xyz, intrinsic, rotation, center, shape)
            human_mask = _load_human_mask(masks_dir, frame_key, shape, mask_dilation)
            valid_for_scale = confidence_masks[local_idx] & (~human_mask)
            scale, match_count = _robust_depth_scale(reference_depth, depth, valid_for_scale)

            record: dict[str, Any] = {
                "frame": frame_key,
                "scale_matches": match_count,
                "accepted": False,
                "scale": scale,
                "points": 0,
            }
            if scale is None:
                record["reject_reason"] = "insufficient_reference_overlap"
                records.append(record)
                print(f"  {frame_key}: skipped, only {match_count} scale matches")
                continue

            scaled_depth = depth * scale
            valid_points = confidence_masks[local_idx] & (~human_mask)
            xyz, rgb = _unproject_depth(
                scaled_depth,
                image_rgbs[local_idx],
                valid_points,
                intrinsic,
                rotation,
                center,
                max_points=max_points_per_view,
                seed=seed + batch_start + local_idx,
            )
            record["accepted"] = len(xyz) > 0
            record["points"] = int(len(xyz))
            records.append(record)
            if len(xyz) == 0:
                print(f"  {frame_key}: skipped, no valid background pixels")
                continue
            dense_xyz_parts.append(xyz)
            dense_rgb_parts.append(rgb)
            print(f"  {frame_key}: scale={scale:.5f}, matches={match_count}, points={len(xyz)}")

    if not dense_xyz_parts:
        manifest = {
            "stage": "dense_background_initialization",
            "complete": False,
            "reason": "no_gen3c_points_accepted",
            "input_background_ply": str(original_ply),
            "output_background_ply": str(fused_ply),
            "selected_views": len(frame_paths),
            "accepted_views": 0,
            "records": records,
        }
        _write_json(manifest_path, manifest)
        raise RuntimeError("Dense background initialization produced no accepted GEN3C points.")

    dense_xyz = np.concatenate(dense_xyz_parts, axis=0)
    dense_rgb = np.concatenate(dense_rgb_parts, axis=0)
    dense_xyz, dense_rgb = _voxel_first(dense_xyz, dense_rgb, voxel_size)
    dense_xyz, dense_rgb = _keep_unoccupied_voxels(dense_xyz, dense_rgb, compact_xyz, voxel_size)
    _write_background_ply(compact_ply, compact_xyz, compact_rgb)
    _write_background_ply(dense_ply, dense_xyz, dense_rgb)

    fused_xyz = np.concatenate([compact_xyz, dense_xyz], axis=0)
    fused_rgb = np.concatenate([compact_rgb, dense_rgb], axis=0)
    preserve_count = len(compact_xyz)
    fused_xyz, fused_rgb = _cap_points(fused_xyz, fused_rgb, max_total_points, preserve_count=preserve_count, seed=seed)
    _write_background_ply(fused_ply, fused_xyz, fused_rgb)

    manifest = {
        "stage": "dense_background_initialization",
        "complete": True,
        "input_background_ply": str(original_ply),
        "compact_background_ply": str(compact_ply),
        "dense_background_ply": str(dense_ply),
        "output_background_ply": str(fused_ply),
        "sample_stride": sample_stride,
        "max_views": max_views,
        "batch_size": batch_size,
        "mask_dilation": mask_dilation,
        "max_points_per_view": max_points_per_view,
        "voxel_size": voxel_size,
        "max_total_points": max_total_points,
        "selected_views": len(frame_paths),
        "accepted_views": sum(1 for record in records if record.get("accepted")),
        "original_points": int(len(reference_xyz)),
        "compact_original_points": int(len(compact_xyz)),
        "dense_points": int(len(dense_xyz)),
        "fused_points": int(len(fused_xyz)),
        "records": records,
    }
    _write_json(manifest_path, manifest)
    print(f"[dense-background-init] wrote dense PLY: {dense_ply}")
    print(f"[dense-background-init] wrote fused PLY: {fused_ply}")
    print(f"[dense-background-init] wrote manifest: {manifest_path}")
    return fused_ply


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-work", type=Path, required=True)
    parser.add_argument("--pi3-root", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--sample-stride", type=int, default=12)
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--mask-dilation", type=int, default=21)
    parser.add_argument("--max-points-per-view", type=int, default=8000)
    parser.add_argument("--voxel-size", type=float, default=0.008)
    parser.add_argument("--max-total-points", type=int, default=500000)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = f"cuda:{args.gpu}" if str(args.gpu).isdigit() else str(args.gpu)
    run_dense_background_init(
        scene_work=args.scene_work,
        pi3_root=args.pi3_root,
        device=device,
        sample_stride=args.sample_stride,
        max_views=args.max_views,
        batch_size=args.batch_size,
        mask_dilation=args.mask_dilation,
        max_points_per_view=args.max_points_per_view,
        voxel_size=args.voxel_size,
        max_total_points=args.max_total_points,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
