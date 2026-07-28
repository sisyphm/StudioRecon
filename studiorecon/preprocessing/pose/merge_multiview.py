"""Merge per-view SMPL tracks into global multiview human tracks."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path


def _ensure_deps() -> None:
    global np, torch, linear_sum_assignment, Rotation, Slerp, tqdm
    import numpy as np
    import torch
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.transform import Rotation, Slerp
    from tqdm import tqdm


def _load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def _save_pickle(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(data, handle)


def _as_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _extract_view_invariant_params(smpl_param) -> tuple[float, np.ndarray, np.ndarray]:
    smpl = _as_numpy(smpl_param)
    return float(smpl[0]), smpl[7:76], smpl[76:86]


def _check_keypoint_quality(person_data: dict, max_depth: float = 40.0) -> bool:
    smpl = person_data.get("smpl_param")
    if smpl is None:
        return False
    smpl_np = _as_numpy(smpl)
    return not (len(smpl_np) >= 4 and abs(float(smpl_np[3])) > max_depth)


def _load_colmap_cameras(composite_dir: Path) -> dict[str, dict]:
    """Load static per-view COLMAP cameras from the Pi3 reconstruction."""
    from studiorecon.data.colmap_loader import (
        qvec2rotmat,
        read_extrinsics_binary,
        read_extrinsics_text,
        read_intrinsics_binary,
        read_intrinsics_text,
    )

    sparse_dir = composite_dir / "undistorted" / "sparse" / "0"
    if not sparse_dir.exists():
        return {}

    try:
        extrinsics = read_extrinsics_binary(sparse_dir / "images.bin")
        intrinsics = read_intrinsics_binary(sparse_dir / "cameras.bin")
    except Exception:
        if not (sparse_dir / "images.txt").exists():
            return {}
        extrinsics = read_extrinsics_text(sparse_dir / "images.txt")
        intrinsics = read_intrinsics_text(sparse_dir / "cameras.txt")

    cameras: dict[str, dict] = {}
    for image in extrinsics.values():
        intr = intrinsics[image.camera_id]
        if intr.model == "SIMPLE_PINHOLE":
            fx = fy = intr.params[0]
            cx, cy = intr.params[1], intr.params[2]
        elif intr.model == "PINHOLE":
            fx, fy, cx, cy = intr.params[:4]
        else:
            continue

        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = qvec2rotmat(image.qvec)
        w2c[:3, 3] = np.asarray(image.tvec)

        frame_name = Path(image.name).stem
        parts = frame_name.rsplit("_", 1)
        view_name = parts[0] if len(parts) == 2 and parts[1].isdigit() else frame_name
        camera = {"w2c": w2c, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "H": intr.height, "W": intr.width}
        cameras[frame_name] = camera
        cameras.setdefault(view_name, camera)
    return cameras


def _load_depth_maps(composite_dir: Path, views: list[str], timestep: str) -> dict[str, np.ndarray]:
    depth_dirs = ("aligned", "original_aligned", "full", "sfm_depths")
    depth_maps = {}
    for view in views:
        for depth_dir_name in depth_dirs:
            depth_path = composite_dir / "depths" / depth_dir_name / f"{view}_{timestep}.npy"
            if not depth_path.exists():
                continue
            depth = np.load(depth_path)
            depth_maps[view] = depth.squeeze() if depth.ndim == 3 else depth
            break
    return depth_maps


def _confident_body_joint_count(person_data: dict, threshold: float = 0.4) -> int:
    body = person_data.get("body")
    if body is None:
        return 0
    body_np = _as_numpy(body)
    if body_np.ndim != 2 or body_np.shape[1] < 3:
        return 0
    confidence = body_np[:, 2]
    return int(np.sum(np.isfinite(confidence) & (confidence >= threshold)))


def _compute_joint_world_positions(
    j2d,
    depth_map: np.ndarray | None,
    camera: dict | None,
    joint_indices: tuple[int, ...] = (8, 1, 9, 12, 2, 5, 0, 3, 6, 10, 13),
) -> dict[int, np.ndarray]:
    if j2d is None or depth_map is None or camera is None:
        return {}
    joints = _as_numpy(j2d)
    height, width = depth_map.shape[:2]
    c2w = np.linalg.inv(camera["w2c"])
    positions = {}
    for idx in joint_indices:
        if idx >= len(joints):
            continue
        x, y = joints[idx, :2]
        if np.isnan(x) or np.isnan(y):
            continue
        u, v = int(round(float(x))), int(round(float(y)))
        if u < 0 or u >= width or v < 0 or v >= height:
            continue

        depth = float(depth_map[v, u])
        if depth <= 0 or np.isnan(depth) or np.isinf(depth) or depth > 50:
            continue

        point_camera = np.array(
            [
                (u - camera["cx"]) * depth / camera["fx"],
                (v - camera["cy"]) * depth / camera["fy"],
                depth,
            ],
            dtype=np.float32,
        )
        positions[idx] = c2w[:3, :3] @ point_camera + c2w[:3, 3]
    return positions


def _joint_world_positions_for_init(
    view_data: dict[str, dict],
    views: list[str],
    timestep: str,
    colmap_cameras: dict[str, dict],
    depth_maps: dict[str, np.ndarray],
) -> dict[str, dict[int, dict[int, np.ndarray]]]:
    positions: dict[str, dict[int, dict[int, np.ndarray]]] = {}
    for view in views:
        if view not in colmap_cameras or view not in depth_maps:
            continue
        frame_name = f"{view}_{timestep}"
        positions[view] = {}
        for person_id, person_dict in view_data[view][0].items():
            if frame_name not in person_dict:
                continue
            joint_positions = _compute_joint_world_positions(
                person_dict[frame_name].get("j2d"),
                depth_maps[view],
                colmap_cameras[view],
            )
            if joint_positions:
                positions[view][person_id] = joint_positions
    return positions


def _median_joint_distance(
    joint_world_positions: dict[str, dict[int, dict[int, np.ndarray]]],
    view_a: str,
    person_a: int,
    view_b: str,
    person_b: int,
) -> float:
    joints_a = joint_world_positions.get(view_a, {}).get(person_a, {})
    joints_b = joint_world_positions.get(view_b, {}).get(person_b, {})
    shared_joints = sorted(set(joints_a) & set(joints_b))
    if not shared_joints:
        return float("inf")
    distances = [np.linalg.norm(joints_a[joint_idx] - joints_b[joint_idx]) for joint_idx in shared_joints]
    return float(np.median(distances))


def _geometry_reid_support(
    *,
    human_id: int,
    target_view: str,
    target_person_id: int,
    mapping: dict[int, dict[str, int]],
    smpls_by_view: dict[str, object],
    joint_world_positions: dict[str, dict[int, dict[int, np.ndarray]]],
    distance_threshold: float = 0.4,
) -> tuple[int, float]:
    distances = []
    for source_view in smpls_by_view:
        if source_view == target_view or source_view not in mapping.get(human_id, {}):
            continue
        source_person_id = mapping[human_id][source_view]
        distance = _median_joint_distance(
            joint_world_positions,
            source_view,
            source_person_id,
            target_view,
            target_person_id,
        )
        if np.isfinite(distance):
            distances.append(distance)
    support = sum(distance <= distance_threshold for distance in distances)
    median_distance = float(np.median(distances)) if distances else float("inf")
    return int(support), median_distance


def _geometry_reid_score(
    *,
    candidate_human_id: int,
    target_view: str,
    target_person_id: int,
    mapping: dict[int, dict[str, int]],
    active_views_by_human: dict[int, set[str]],
    joint_world_positions: dict[str, dict[int, dict[int, np.ndarray]]],
    distance_threshold: float = 0.4,
) -> tuple[int, float]:
    distances = []
    for source_view in active_views_by_human.get(candidate_human_id, set()):
        if source_view == target_view or source_view not in mapping.get(candidate_human_id, {}):
            continue
        source_person_id = mapping[candidate_human_id][source_view]
        distance = _median_joint_distance(
            joint_world_positions,
            source_view,
            source_person_id,
            target_view,
            target_person_id,
        )
        if np.isfinite(distance):
            distances.append(distance)
    support = sum(distance <= distance_threshold for distance in distances)
    median_distance = float(np.median(distances)) if distances else float("inf")
    return int(support), median_distance


def _compute_similarity(data_a: dict, data_b: dict, pose_weight: float = 100.0, beta_weight: float = 30.0) -> float:
    _, pose_a, beta_a = _extract_view_invariant_params(data_a["smpl_param"])
    _, pose_b, beta_b = _extract_view_invariant_params(data_b["smpl_param"])
    pose_sim = np.exp(-np.linalg.norm(pose_a - pose_b) / 1.2)
    beta_sim = 1.0 / (1.0 + np.linalg.norm(beta_a - beta_b) / np.sqrt(len(beta_a)))
    return float((pose_weight * pose_sim + beta_weight * beta_sim) / (pose_weight + beta_weight))


def _fuse_smpl_params(smpls_by_view: dict[str, object], reference_view: str) -> tuple[torch.Tensor | None, bool]:
    if not smpls_by_view:
        return None, False

    scales = []
    poses = []
    betas = []
    ref_translation = None
    ref_rotation = None
    has_reference = False

    for view_name, smpl_param in smpls_by_view.items():
        smpl_np = _as_numpy(smpl_param)
        scales.append(smpl_np[0])
        poses.append(smpl_np[7:76])
        betas.append(smpl_np[76:86])
        if view_name == reference_view:
            ref_translation = smpl_np[1:4]
            ref_rotation = smpl_np[4:7]
            has_reference = True

    if ref_translation is None or ref_rotation is None:
        first = _as_numpy(next(iter(smpls_by_view.values())))
        ref_translation = first[1:4]
        ref_rotation = first[4:7]

    fused = np.concatenate([[np.mean(scales)], ref_translation, ref_rotation, np.mean(poses, axis=0), np.mean(betas, axis=0)])
    return torch.from_numpy(fused).float(), has_reference


def _load_view_data(pose_dir: Path, views: list[str]) -> dict[str, dict]:
    view_data = {}
    for view in views:
        merged_path = pose_dir / "per_view" / view / "merged_result.pkl"
        if not merged_path.exists():
            raise FileNotFoundError(f"Missing per-view merged result: {merged_path}")
        view_data[view] = _load_pickle(merged_path)
        print(f"Loaded {view}: {len(view_data[view][0])} person tracks")
    return view_data


def _collect_timesteps(view_data: dict[str, dict]) -> list[str]:
    timesteps = set()
    for data in view_data.values():
        for person_dict in data[0].values():
            for frame_name in person_dict:
                timesteps.add(frame_name.split("_")[-1])
    return sorted(timesteps, key=int)


def _robust_reference_candidates(
    view_data: dict[str, dict],
    view: str,
    timestep: str,
    joint_world_positions: dict[str, dict[int, dict[int, np.ndarray]]],
) -> list[tuple[int, dict]]:
    frame_name = f"{view}_{timestep}"
    candidates = []
    for person_id, person_dict in view_data[view][0].items():
        if frame_name not in person_dict:
            continue
        person_data = person_dict[frame_name]
        if person_id not in joint_world_positions.get(view, {}):
            continue
        if _confident_body_joint_count(person_data) < 8:
            continue
        candidates.append((person_id, person_data))
    return sorted(candidates, key=lambda item: item[0])


def _robust_candidate_support(
    view_data: dict[str, dict],
    views: list[str],
    view: str,
    person_id: int,
    timestep: str,
    joint_world_positions: dict[str, dict[int, dict[int, np.ndarray]]],
    distance_threshold: float = 0.4,
) -> tuple[int, float]:
    best_distances = []
    for other_view in views:
        if other_view == view:
            continue
        best_distance = float("inf")
        for other_person_id, other_data in _robust_reference_candidates(view_data, other_view, timestep, joint_world_positions):
            if _confident_body_joint_count(other_data) < 8:
                continue
            distance = _median_joint_distance(joint_world_positions, view, person_id, other_view, other_person_id)
            best_distance = min(best_distance, distance)
        if np.isfinite(best_distance):
            best_distances.append(best_distance)
    support_count = sum(distance <= distance_threshold for distance in best_distances)
    median_distance = float(np.median(best_distances)) if best_distances else float("inf")
    return int(support_count), median_distance


def _score_view_as_reference(
    view_data: dict[str, dict],
    views: list[str],
    view: str,
    timestep: str,
    num_humans: int,
    joint_world_positions: dict[str, dict[int, dict[int, np.ndarray]]],
) -> tuple | None:
    view_idx = views.index(view)
    candidates = _robust_reference_candidates(view_data, view, timestep, joint_world_positions)
    supports = [
        (*_robust_candidate_support(view_data, views, view, person_id, timestep, joint_world_positions), person_id)
        for person_id, _ in candidates
    ]
    ranked = sorted(supports, key=lambda item: (-item[0], item[1], item[2]))[:num_humans]
    if len(ranked) < num_humans:
        return None
    return (
        sum(item[0] for item in ranked),
        -max(0, len(candidates) - num_humans),
        -sum(item[1] for item in ranked),
        -view_idx,
    )


def _select_reference_view(
    requested_reference_view: str,
    view_data: dict[str, dict],
    views: list[str],
    init_timestep: str,
    num_humans: int,
    joint_world_positions: dict[str, dict[int, dict[int, np.ndarray]]],
) -> str:
    if requested_reference_view not in {"", "auto"}:
        if requested_reference_view not in views:
            raise ValueError(f"reference_view={requested_reference_view} is not in train views: {views}")
        return requested_reference_view

    scored_views = []
    for view_idx, view in enumerate(views):
        score = _score_view_as_reference(
            view_data,
            views,
            view,
            init_timestep,
            num_humans,
            joint_world_positions,
        )
        if score is None:
            continue
        scored_views.append((score, view))

    if not scored_views:
        raise ValueError(f"Could not auto-select a reference view with {num_humans} reliable humans at frame {init_timestep}")

    reference_view = max(scored_views, key=lambda item: item[0])[1]
    print(f"Auto-selected reference view: {reference_view}")
    return reference_view


def _select_init_timestep(
    requested_init_frame: int | str,
    view_data: dict[str, dict],
    views: list[str],
    timesteps: list[str],
    num_humans: int,
    composite_dir: Path,
    colmap_cameras: dict[str, dict],
) -> str:
    if str(requested_init_frame) != "auto":
        init_timestep = f"{int(requested_init_frame):05d}"
        if init_timestep not in timesteps:
            raise ValueError(f"Initialization frame {init_timestep} not found. Available first frames: {timesteps[:10]}")
        return init_timestep

    best_score = None
    best_timestep = None
    for timestep in timesteps:
        depth_maps = _load_depth_maps(composite_dir, views, timestep)
        joint_world_positions = _joint_world_positions_for_init(view_data, views, timestep, colmap_cameras, depth_maps)
        timestep_scores = [
            _score_view_as_reference(
                view_data,
                views,
                view,
                timestep,
                num_humans,
                joint_world_positions,
            )
            for view in views
        ]
        timestep_scores = [score for score in timestep_scores if score is not None]
        if not timestep_scores:
            continue
        best_view_score = max(timestep_scores)
        score = (
            best_view_score[0],
            best_view_score[1],
            -abs(int(timestep) - int(timesteps[0])),
            best_view_score[2],
            best_view_score[3],
        )
        if best_score is None or score > best_score:
            best_score = score
            best_timestep = timestep

    if best_timestep is None:
        raise ValueError(f"Could not auto-select an initialization frame with {num_humans} reliable humans")
    print(f"Auto-selected initialization frame: {best_timestep}")
    return best_timestep


def _initial_mapping(
    view_data: dict[str, dict],
    views: list[str],
    reference_view: str,
    num_humans: int,
    init_timestep: str,
    joint_world_positions: dict[str, dict[int, dict[int, np.ndarray]]],
) -> dict[int, dict[str, int]]:
    reference_persons = _robust_reference_candidates(view_data, reference_view, init_timestep, joint_world_positions)
    if len(reference_persons) < num_humans:
        raise ValueError(
            f"Reference view {reference_view} has {len(reference_persons)} humans at frame {init_timestep}, "
            f"expected {num_humans}"
        )

    reference_persons = sorted(reference_persons, key=lambda item: item[0])[:num_humans]
    mapping = {human_id: {reference_view: person_id} for human_id, (person_id, _) in enumerate(reference_persons)}
    robust_geometry_available = reference_view in joint_world_positions and len(joint_world_positions) >= 2
    if not robust_geometry_available:
        raise ValueError("Multi-view human association requires COLMAP cameras and aligned depth maps")
    print("Initializing human IDs with confidence-gated multi-joint 3D distances")

    for view in views:
        if view == reference_view:
            continue
        frame_name = f"{view}_{init_timestep}"
        if view not in joint_world_positions:
            print(f"{view}: no COLMAP/depth joint positions; skipping robust geometry association")
            continue
        view_persons = [
            (person_id, person_dict[frame_name])
            for person_id, person_dict in view_data[view][0].items()
            if frame_name in person_dict and _confident_body_joint_count(person_dict[frame_name]) >= 8
        ]
        if not view_persons:
            print(f"{view}: no valid persons at initialization frame")
            continue

        penalty = 5.0
        distance = np.full((num_humans, len(view_persons)), penalty, dtype=np.float32)
        for human_id, (reference_person_id, _) in enumerate(reference_persons):
            for person_idx, (target_person_id, _) in enumerate(view_persons):
                dist = _median_joint_distance(joint_world_positions, reference_view, reference_person_id, view, target_person_id)
                if np.isfinite(dist):
                    distance[human_id, person_idx] = dist

        rows, cols = linear_sum_assignment(distance)
        for human_id, person_idx in zip(rows, cols):
            person_id = view_persons[person_idx][0]
            dist = float(distance[human_id, person_idx])
            if dist <= 0.4:
                mapping[human_id][view] = person_id
                print(f"Human {human_id}: {view} person_{person_id} initialized with robust_dist={dist:.3f}m")
            elif dist >= penalty:
                print(f"Human {human_id}: no robust 3D position for best {view} candidate person_{person_id}")
            else:
                print(f"Human {human_id}: rejected {view} person_{person_id} robust_dist={dist:.3f}m")

    return mapping

def _collect_existing_views(
    human_id: int,
    timestep: str,
    views: list[str],
    mapping: dict[int, dict[str, int]],
    view_data: dict[str, dict],
    reference_view: str,
) -> tuple[dict[str, object], dict]:
    smpls_by_view = {}
    additional_data = {}
    for view in views:
        if view not in mapping[human_id]:
            continue
        person_id = mapping[human_id][view]
        frame_name = f"{view}_{timestep}"
        shot_dict = view_data[view][0]
        if person_id in shot_dict and frame_name in shot_dict[person_id]:
            frame_data = shot_dict[person_id][frame_name]
            smpls_by_view[view] = frame_data["smpl_param"]
            if view == reference_view:
                additional_data = {"bbox": frame_data.get("bbox"), "j2d": frame_data.get("j2d"), "body": frame_data.get("body")}
        else:
            del mapping[human_id][view]
    return smpls_by_view, additional_data


def _rematch_missing_views(
    human_id: int,
    timestep: str,
    views: list[str],
    mapping: dict[int, dict[str, int]],
    historical_mapping: dict[int, dict[str, int]],
    view_data: dict[str, dict],
    smpls_by_view: dict[str, object],
    joint_world_positions: dict[str, dict[int, dict[int, np.ndarray]]],
    active_views_by_human: dict[int, set[str]],
    num_humans: int,
) -> None:
    if not smpls_by_view:
        return

    for view in views:
        if view in mapping[human_id]:
            continue
        frame_name = f"{view}_{timestep}"
        shot_dict = view_data[view][0]
        used_person_ids = {mapping[other_id].get(view) for other_id in range(num_humans)}
        historical_person_id = historical_mapping[human_id].get(view)

        if (
            historical_person_id is not None
            and historical_person_id in shot_dict
            and frame_name in shot_dict[historical_person_id]
            and historical_person_id not in used_person_ids
        ):
            frame_data = shot_dict[historical_person_id][frame_name]
            if _check_keypoint_quality(frame_data):
                mapping[human_id][view] = historical_person_id
                smpls_by_view[view] = frame_data["smpl_param"]
                continue

        reserved_person_ids = {
            historical_mapping[other_id][view]
            for other_id in range(num_humans)
            if other_id != human_id and view in historical_mapping[other_id]
        }

        geometry_candidates = []
        for person_id, person_dict in shot_dict.items():
            if person_id in used_person_ids or person_id in reserved_person_ids or frame_name not in person_dict:
                continue
            person_data = person_dict[frame_name]
            if _confident_body_joint_count(person_data) < 8:
                continue
            if person_id not in joint_world_positions.get(view, {}):
                continue
            support, median_distance = _geometry_reid_support(
                human_id=human_id,
                target_view=view,
                target_person_id=person_id,
                mapping=mapping,
                smpls_by_view=smpls_by_view,
                joint_world_positions=joint_world_positions,
            )
            if support < 2 or median_distance > 0.4:
                continue
            other_scores = [
                _geometry_reid_score(
                    candidate_human_id=other_id,
                    target_view=view,
                    target_person_id=person_id,
                    mapping=mapping,
                    active_views_by_human=active_views_by_human,
                    joint_world_positions=joint_world_positions,
                )
                for other_id in range(num_humans)
                if other_id != human_id
            ]
            competing_support = max((score[0] for score in other_scores), default=0)
            competing_distance = min((score[1] for score in other_scores if np.isfinite(score[1])), default=float("inf"))
            if competing_support > support:
                continue
            if competing_support == support and np.isfinite(competing_distance) and competing_distance <= median_distance + 0.05:
                continue
            geometry_candidates.append((support, median_distance, person_id, person_data))

        if geometry_candidates:
            support, median_distance, person_id, frame_data = sorted(
                geometry_candidates,
                key=lambda item: (-item[0], item[1], item[2]),
            )[0]
            mapping[human_id][view] = person_id
            historical_mapping[human_id][view] = person_id
            smpls_by_view[view] = frame_data["smpl_param"]
            print(
                f"Human {human_id}: {view} person_{person_id} re-acquired "
                f"with {support} geometry supports, robust_dist={median_distance:.3f}m"
            )
            continue


def _write_human_frame(
    result: dict,
    human_id: int,
    frame_name: str,
    timestep: str,
    smpls_by_view: dict[str, object],
    additional_data: dict,
    mapping: dict[int, dict[str, int]],
    view_data: dict[str, dict],
    reference_view: str,
) -> None:
    if not smpls_by_view:
        return
    fused_smpl, has_reference = _fuse_smpl_params(smpls_by_view, reference_view)
    if fused_smpl is None:
        return

    if not additional_data:
        first_view = next(iter(smpls_by_view))
        first_person_id = mapping[human_id][first_view]
        first_frame = f"{first_view}_{timestep}"
        frame_data = view_data[first_view][0][first_person_id][first_frame]
        additional_data = {"bbox": frame_data.get("bbox"), "j2d": frame_data.get("j2d"), "body": frame_data.get("body")}

    result[0][human_id][frame_name] = {
        "smpl_param": fused_smpl,
        "bbox": additional_data.get("bbox"),
        "j2d": additional_data.get("j2d"),
        "body": additional_data.get("body"),
        "has_reference": has_reference,
        "was_interpolated": False,
        "num_views": len(smpls_by_view),
        "views": list(smpls_by_view.keys()),
        "view_person_map": {view: mapping[human_id][view] for view in smpls_by_view},
    }


def _propagate(
    frame_names: list[str],
    mapping: dict[int, dict[str, int]],
    historical_mapping: dict[int, dict[str, int]],
    result: dict,
    view_data: dict[str, dict],
    views: list[str],
    reference_view: str,
    num_humans: int,
    composite_dir: Path,
    colmap_cameras: dict[str, dict],
) -> None:
    for frame_name in tqdm(frame_names, desc="Merging frames"):
        timestep = frame_name.split("_")[-1]
        depth_maps = _load_depth_maps(composite_dir, views, timestep)
        joint_world_positions = _joint_world_positions_for_init(view_data, views, timestep, colmap_cameras, depth_maps)
        frame_smpls_by_human = {}
        frame_additional_by_human = {}
        for human_id in range(num_humans):
            smpls_by_view, additional_data = _collect_existing_views(human_id, timestep, views, mapping, view_data, reference_view)
            frame_smpls_by_human[human_id] = smpls_by_view
            frame_additional_by_human[human_id] = additional_data

        active_views_by_human = {
            human_id: set(frame_smpls_by_human[human_id])
            for human_id in range(num_humans)
        }
        for human_id in range(num_humans):
            _rematch_missing_views(
                human_id,
                timestep,
                views,
                mapping,
                historical_mapping,
                view_data,
                frame_smpls_by_human[human_id],
                joint_world_positions,
                active_views_by_human,
                num_humans,
            )
            active_views_by_human[human_id] = set(frame_smpls_by_human[human_id])

        for human_id in range(num_humans):
            _write_human_frame(
                result,
                human_id,
                frame_name,
                timestep,
                frame_smpls_by_human[human_id],
                frame_additional_by_human[human_id],
                mapping,
                view_data,
                reference_view,
            )


def _interpolate_reference_extrinsics(result: dict, frame_names: list[str], reference_view: str, num_humans: int) -> None:
    for human_id in range(num_humans):
        person_dict = result[0][human_id]
        reference_frames = [name for name in frame_names if name in person_dict and person_dict[name].get("has_reference")]
        missing_reference = [name for name in frame_names if name in person_dict and not person_dict[name].get("has_reference")]
        if not reference_frames or not missing_reference:
            continue

        ref_indices = np.array([int(name.split("_")[-1]) for name in reference_frames])
        translations = np.array([person_dict[name]["smpl_param"][1:4].detach().cpu().numpy() for name in reference_frames])
        rotations = np.array([person_dict[name]["smpl_param"][4:7].detach().cpu().numpy() for name in reference_frames])
        order = np.argsort(ref_indices)
        ref_indices = ref_indices[order]
        translations = translations[order]
        rotations = rotations[order]

        ref_view_person_id = None
        for name in reference_frames:
            view_map = person_dict[name].get("view_person_map", {})
            if reference_view in view_map:
                ref_view_person_id = view_map[reference_view]
                break

        rotation_slerp = Slerp(ref_indices, Rotation.from_rotvec(rotations)) if len(ref_indices) > 1 else None

        for name in missing_reference:
            frame_idx = int(name.split("_")[-1])
            if len(ref_indices) == 1 or frame_idx <= ref_indices.min():
                translation = translations[0]
                rotation = rotations[0]
            elif frame_idx >= ref_indices.max():
                translation = translations[-1]
                rotation = rotations[-1]
            else:
                translation = np.array([np.interp(frame_idx, ref_indices, translations[:, axis]) for axis in range(3)])
                rotation = rotation_slerp(frame_idx).as_rotvec()

            smpl_param = person_dict[name]["smpl_param"]
            smpl_param[1:4] = torch.from_numpy(translation).float()
            smpl_param[4:7] = torch.from_numpy(rotation).float()
            person_dict[name]["has_reference"] = True
            person_dict[name]["was_interpolated"] = True
            if ref_view_person_id is not None:
                view_map = person_dict[name].get("view_person_map", {})
                view_map[reference_view] = ref_view_person_id
                person_dict[name]["view_person_map"] = view_map


def run(
    pose_dir: Path,
    composite_dir: Path,
    views: list[str],
    reference_view: str,
    num_humans: int,
    init_frame_idx: int | str,
) -> None:
    _ensure_deps()
    print("Human association: confidence-gated multi-joint geometry")

    view_data = _load_view_data(pose_dir, views)
    timesteps = _collect_timesteps(view_data)
    if not timesteps:
        raise ValueError(f"No timesteps found in per-view merged results under {pose_dir}")

    colmap_cameras = _load_colmap_cameras(composite_dir)
    init_timestep = _select_init_timestep(
        init_frame_idx,
        view_data,
        views,
        timesteps,
        num_humans,
        composite_dir,
        colmap_cameras,
    )
    init_frame_num = int(init_timestep)
    depth_maps = _load_depth_maps(composite_dir, views, init_timestep)
    joint_world_positions = _joint_world_positions_for_init(view_data, views, init_timestep, colmap_cameras, depth_maps)
    reference_view = _select_reference_view(
        reference_view,
        view_data,
        views,
        init_timestep,
        num_humans,
        joint_world_positions,
    )
    frame_names = [f"{reference_view}_{timestep}" for timestep in timesteps]
    initial_mapping = _initial_mapping(
        view_data,
        views,
        reference_view,
        num_humans,
        init_timestep,
        joint_world_positions,
    )
    historical_mapping = {human_id: dict(initial_mapping[human_id]) for human_id in range(num_humans)}
    result = {0: {human_id: {} for human_id in range(num_humans)}}

    forward_frames = [name for name in frame_names if int(name.split("_")[-1]) >= init_frame_num]
    backward_frames = list(reversed([name for name in frame_names if int(name.split("_")[-1]) < init_frame_num]))

    print(f"Forward propagation: {len(forward_frames)} frames")
    _propagate(
        forward_frames,
        {human_id: dict(initial_mapping[human_id]) for human_id in range(num_humans)},
        {human_id: dict(historical_mapping[human_id]) for human_id in range(num_humans)},
        result,
        view_data,
        views,
        reference_view,
        num_humans,
        composite_dir,
        colmap_cameras,
    )

    print(f"Backward propagation: {len(backward_frames)} frames")
    _propagate(
        backward_frames,
        {human_id: dict(initial_mapping[human_id]) for human_id in range(num_humans)},
        {human_id: dict(historical_mapping[human_id]) for human_id in range(num_humans)},
        result,
        view_data,
        views,
        reference_view,
        num_humans,
        composite_dir,
        colmap_cameras,
    )

    _interpolate_reference_extrinsics(result, frame_names, reference_view, num_humans)

    output_path = pose_dir / "merged_result.pkl"
    _save_pickle(result, output_path)
    print(f"Saved multiview merged result to {output_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-dir", type=Path, required=True)
    parser.add_argument("--composite-dir", type=Path, required=True)
    parser.add_argument("--views", required=True, help="Comma-separated view names, e.g. view_0,view_1")
    parser.add_argument("--reference-view", default="auto", help="Anchor/canonical view. Use 'auto' to infer it from init-frame detections.")
    parser.add_argument("--num-humans", dest="num_humans", type=int)
    parser.add_argument("--init-frame-idx", default="auto", help="Initialization frame index or 'auto'.")
    args = parser.parse_args(argv)
    if args.num_humans is None:
        parser.error("--num-humans is required")
    run(
        pose_dir=args.pose_dir,
        composite_dir=args.composite_dir,
        views=[x.strip() for x in args.views.split(",") if x.strip()],
        reference_view=args.reference_view,
        num_humans=args.num_humans,
        init_frame_idx=args.init_frame_idx,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
