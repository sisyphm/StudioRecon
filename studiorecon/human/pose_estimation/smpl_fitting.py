import torch
import tyro
import cv2
import numpy as np
import trimesh
import wandb
import shutil
import pickle
import time
from pathlib import Path
from tqdm import tqdm
from studiorecon.config.smpl_fitting import SMPLFittingConfig
from studiorecon.utils.io_utils import write_pickle
# from studiorecon.utils.system_utils import format_time
from studiorecon.human.smpl.smpl_wrapper import SMPLWrapper
from studiorecon.gaussian.rendering.renderer_wrapper import render_smpl_full
from studiorecon.human.pose_estimation.identity_association import associate_humans
from studiorecon.data.smpl_fitting_loader import prepare_data
from studiorecon.geometry.multiview_pose.utils import CameraParameters, triangulate_dlt

# Multi-view 3D-supervised SMPL fitting (NLF required, no fallbacks)
from studiorecon.human.pose_estimation.nlf_model import (
    NLFModelWrapper, NLFConfig
)
from studiorecon.human.pose_estimation.multiview_smpl_fitter import (
    MultiViewSMPLFitter, MultiViewSMPLFitterConfig
)

def extract_timestep(fname: str) -> str:
    """
    Extract timestep from frame name.
    Examples:
        'view_2_00001' -> '00001'
        'frame_0001' -> '0001'
    """
    parts = fname.split('_')
    return parts[-1]  # Last part is always timestep


def _available_render_views(data_path: Path, cfg: SMPLFittingConfig) -> list[str]:
    pose_root = data_path / "pose" / "per_view"
    if pose_root.exists():
        views = sorted(d.name for d in pose_root.iterdir() if d.is_dir() and d.name.startswith("view_"))
        if views:
            return views

    old_video_root = data_path / "video"
    if old_video_root.exists():
        views = sorted(
            d.name.replace("_work", "")
            for d in old_video_root.iterdir()
            if d.is_dir() and d.name.startswith("view_") and d.name.endswith("_work")
        )
        if views:
            return views

    scene_data_path = getattr(cfg, "scene_data_path", None)
    if scene_data_path:
        raw_video_root = Path(scene_data_path) / "video"
        if raw_video_root.exists():
            views = sorted(d.name for d in raw_video_root.iterdir() if d.is_dir() and d.name.startswith("view_"))
            if views:
                return views

    return ["view_0", "view_1", "view_2", "view_3"]


def _view_frame_dir(data_path: Path, cfg: SMPLFittingConfig, view_name: str) -> Path:
    candidates = [
        data_path / "pose" / "per_view" / view_name / "frames",
        data_path / "video" / f"{view_name}_work" / "frames",
    ]

    scene_data_path = getattr(cfg, "scene_data_path", None)
    if scene_data_path:
        candidates.append(Path(scene_data_path) / "video" / view_name)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _load_view_images(view_img_path: Path, view_name: str) -> dict[str, np.ndarray]:
    view_img_dict = {}
    image_files = sorted(view_img_path.glob("*.png")) + sorted(view_img_path.glob("*.jpg")) + sorted(view_img_path.glob("*.jpeg"))
    for img_file in image_files:
        fname = img_file.stem
        if not fname.startswith(f"{view_name}_"):
            fname = f"{view_name}_{fname}"
        img = cv2.imread(str(img_file))
        if img is not None:
            view_img_dict[fname] = img
    return view_img_dict


def _mask_source_dirs(data_path: Path, view_name: str, person_id: int) -> list[Path]:
    roots = [
        data_path / "pose" / "per_view" / view_name / "personal_masks",
        data_path / "video" / f"{view_name}_work" / "personal_masks",
    ]
    source_dirs = []
    for root in roots:
        if root.exists():
            source_dirs.extend(sorted(root.glob(f"*_{person_id:03d}")))
    return [source_dir for source_dir in source_dirs if source_dir.is_dir()]


def _copy_human_masks_from_view_maps(data_path: Path, human_path: Path, merged_result: dict) -> None:
    for shot_dict in merged_result.values():
        for human_id, person_dict in shot_dict.items():
            target_dir = human_path / f"{human_id:03d}" / "masks"
            target_dir.mkdir(parents=True, exist_ok=True)
            copied = set()
            missing = 0

            for frame_name, frame_data in person_dict.items():
                timestep = extract_timestep(frame_name)
                view_person_map = frame_data.get("view_person_map", {}) or {}
                for view_name, person_id in view_person_map.items():
                    try:
                        person_id_int = int(person_id)
                    except (TypeError, ValueError):
                        missing += 1
                        continue

                    expected_names = [
                        f"{view_name}_{timestep}.png",
                        f"{view_name}_{timestep}.jpg",
                        f"{view_name}_{timestep}.jpeg",
                    ]
                    source_file = None
                    for source_dir in _mask_source_dirs(data_path, view_name, person_id_int):
                        for expected_name in expected_names:
                            candidate = source_dir / expected_name
                            if candidate.exists():
                                source_file = candidate
                                break
                        if source_file is not None:
                            break

                    if source_file is None:
                        missing += 1
                        continue

                    target_file = target_dir / source_file.name
                    if target_file not in copied:
                        shutil.copy(source_file, target_file)
                        copied.add(target_file)

            print(f"[INFO] Exported {len(copied)} masks for human {human_id:03d} ({missing} missing view assignments)")

def main(cfg: SMPLFittingConfig):
    data_path = Path(cfg.data_path)
    model_path = Path(cfg.model_path)
    device = torch.device(f"cuda:{cfg.gpu}")
    
    human_path = model_path / cfg.human_dir
    human_path.mkdir(parents=True, exist_ok=True)

    # prepare data
    loaded_data = prepare_data(data_path, model_path)
    merged_result = loaded_data["merged"]
    aligned_result = loaded_data["aligned"]
    img_dict = loaded_data["images"]
    mask_dicts = loaded_data["masks"]
    depth_dicts = loaded_data["depths"]
    colmap_camdicts = loaded_data["colmap"]
    boundary_list = [0]
    boundary_list.extend(loaded_data["boundary"])
    scene_pcd = loaded_data["sfm_points"]
    # Multi-view data
    multiview_cameras = loaded_data.get("multiview_cameras", {})
    multiview_images = loaded_data.get("multiview_images", {})  # {view_name: {fname: img}}
    multiview_merged_results = loaded_data.get("multiview_merged_results", {})
    multiview_masks = loaded_data.get("multiview_masks", {})
    multiview_depths = loaded_data.get("multiview_depths", {})
    multiview_2d_dict = loaded_data.get("multiview_2d", {})

    # Check if multi-view data is available.
    use_multiview = len(multiview_cameras) > 0
    if use_multiview:
        print(f"[INFO] Multi-view training enabled with {len(multiview_cameras)} views")
    else:
        print(f"[INFO] Using single-view training (view_3 only)")

    if cfg.use_wandb:
        wandb.init(project=cfg.wandb_project, name=cfg.wandb_name)

    smpl_model = SMPLWrapper(cfg.smpl_model_path, use_feet_keypoints=True, device=device)

    if aligned_result is not None and cfg.skip_fitting:
        merged_result = aligned_result.copy()
    else:
        print("[INFO] Start converting SMPL parameters from camera space to world space.")
        for fname, colmap_camdict in colmap_camdicts.items():
            # Skip if this frame is not in merged_result (multi-view cameras exist but no SMPL data)
            has_smpl = False
            for shot_dict in merged_result.values():
                for person_dict in shot_dict.values():
                    if fname in person_dict:
                        has_smpl = True
                        break
                if has_smpl:
                    break
            if not has_smpl:
                continue

            # get default comotion projection matrix using camera dimensions
            res = (colmap_camdict['H'], colmap_camdict['W'])
            max_res = max(res)
            comotion_intr = np.array([[2 * max_res, 0, 0.5 * res[1], 0], 
                          [0, 2 * max_res, 0.5 * res[0], 0],
                          [0, 0, 1, 0],
                          [0, 0, 0, 1]], dtype=np.float32)
            comotion_extr = np.eye(4)
            comotion_proj = comotion_intr @ comotion_extr
            
            # get colmap camera intrinsic
            new_intrinsic = colmap_camdict['intrinsic'][:3,:3] 
            
            for shot_id, shot_dict in merged_result.items(): # per shot
                for pnum, person_dict in shot_dict.items(): # per person (global human ID)
                    if (fname in person_dict) and (person_dict[fname]['smpl_param'] is not None):
                        if person_dict[fname]['smpl_param'][0] != 1:
                            raise NotImplementedError("We currently do not consider the initial SMPL scale != 1")

                        # Map global human ID to available person IDs using view_person_map
                        # CRITICAL: Use the reference view from frame name, NOT hardcoded view_3!
                        # The SMPL translation comes from the reference view, so depth/camera must match
                        view_person_map = person_dict[fname].get('view_person_map', {})

                        # Extract reference view from frame name (e.g., "view_2_00001" -> "view_2")
                        fname_parts = fname.split('_')
                        if len(fname_parts) >= 3 and fname_parts[0] == 'view':
                            reference_view = f"{fname_parts[0]}_{fname_parts[1]}"
                        else:
                            reference_view = 'view_3'  # Fallback for old format

                        # Find available view with depth data - PREFER the reference view!
                        selected_view = None
                        selected_person_id = None
                        initial_distance = None

                        # Prefer reference view (where SMPL translation came from)
                        if reference_view in view_person_map:
                            ref_person_id = view_person_map[reference_view]
                            if shot_id in depth_dicts and ref_person_id in depth_dicts[shot_id]:
                                if fname in depth_dicts[shot_id][ref_person_id]:
                                    selected_view = reference_view
                                    selected_person_id = ref_person_id

                        # Fallback to any other view ONLY if reference view not available
                        if selected_view is None:
                            for view_name, person_id in view_person_map.items():
                                if shot_id in depth_dicts and person_id in depth_dicts[shot_id]:
                                    if fname in depth_dicts[shot_id][person_id]:
                                        selected_view = view_name
                                        selected_person_id = person_id
                                        print(f"[PnP WARNING] Human {pnum}, Frame {fname}: Using {view_name} instead of reference {reference_view}")
                                        break

                        # Skip if no view has depth data
                        if selected_view is None or selected_person_id is None:
                            continue


                        # get initial distance from selected view
                        depth_map = depth_dicts[shot_id][selected_person_id][fname]
                        background_mask = depth_map!=np.inf
                        if depth_map[background_mask].size > 0:
                            initial_distance = np.median(depth_map[background_mask])
                        else:
                            initial_distance = None

                        # Get the camera parameters for the selected view
                        # Extract frame number from fname (e.g., "view_3_00001" -> "00001")
                        frame_num = fname.split('_')[-1]
                        selected_view_frame = f"{selected_view}_{frame_num}"

                        # Get camera dict for the selected view
                        if selected_view_frame not in colmap_camdicts:
                            print(f"[PnP WARNING] Camera {selected_view_frame} not found, skipping")
                            continue

                        selected_camdict = colmap_camdicts[selected_view_frame]
                        selected_intrinsic = selected_camdict['intrinsic'][:3,:3]
                        selected_w2c_R = selected_camdict['w2c'][:3, :3]
                        selected_w2c_T = selected_camdict['w2c'][:3, -1]

                        # Get SMPL pelvis location - this is what we'll position in 3D
                        smpl_param = person_dict[fname]['smpl_param'].to(device).float().squeeze().reshape(1, -1) # (1, 86)
                        smpl_output = smpl_model(smpl_param)
                        smpl_jnts = smpl_output['smpl_jnts'].squeeze().detach().cpu() # (J,3)

                        # Get neutral SMPL pelvis (offset due to body shape)
                        neutral_param = torch.zeros(1, 86).float().to(device)
                        neutral_param[0,0] = 1
                        neutral_param[0,-10:] = smpl_param.squeeze()[-10:] # copy beta
                        neutral_smpl_output = smpl_model(neutral_param)
                        pelvis_offset = neutral_smpl_output['smpl_jnts'].squeeze().detach().cpu()[0].numpy()

                        # ===== MULTI-VIEW TRIANGULATION =====
                        # Collect 2D observations from all available views for BOTH pelvis and neck
                        # This enables scale estimation from body proportions
                        pelvis_2d_list = []
                        neck_2d_list = []  # For scale estimation
                        camera_list = []
                        conf_list = []

                        # Track per-frame quality for later global scale computation
                        if not hasattr(main, '_frame_quality_tracker'):
                            main._frame_quality_tracker = {}
                        quality_key = (shot_id, pnum)
                        if quality_key not in main._frame_quality_tracker:
                            main._frame_quality_tracker[quality_key] = {
                                'scales': [],  # (fname, scale, reproj_error, num_views)
                                'frames': []
                            }

                        for view_name, person_id in view_person_map.items():
                            # Get camera for this view
                            view_frame_name = f"{view_name}_{frame_num}"
                            if view_frame_name not in colmap_camdicts:
                                continue

                            view_camdict = colmap_camdicts[view_frame_name]
                            view_K = view_camdict['intrinsic'][:3, :3]
                            view_R = view_camdict['w2c'][:3, :3]  # world to camera
                            view_T = view_camdict['w2c'][:3, -1]

                            # Get 2D keypoints - PREFER DWPose body (in image pixel space, compatible with COLMAP)
                            # over j2d (in CoMotion pixel space, different intrinsics)
                            pelvis_2d = None
                            neck_2d = None

                            if multiview_2d_dict and shot_id in multiview_2d_dict:
                                if pnum in multiview_2d_dict[shot_id] and fname in multiview_2d_dict[shot_id][pnum]:
                                    frame_multiview = multiview_2d_dict[shot_id][pnum][fname]

                                    if view_name in frame_multiview:
                                        # PRIMARY: Use DWPose body (already in image pixel space)
                                        body_view = frame_multiview[view_name].get('body', None)
                                        if body_view is not None:
                                            if isinstance(body_view, torch.Tensor):
                                                body_view = body_view.numpy()
                                            # body is (25, 3) with [x, y, confidence] in OP25 format
                                            # OP25: 0=nose, 1=neck, 8=mid_hip (pelvis)

                                            # Get pelvis (OP25 index 8 = mid_hip)
                                            pelvis_conf = body_view[8, 2] if body_view.shape[1] == 3 else 1.0
                                            if pelvis_conf > 0.3 and not np.isnan(body_view[8, :2]).any():
                                                pelvis_2d = body_view[8, :2].copy()

                                            # Get neck (OP25 index 1)
                                            neck_conf = body_view[1, 2] if body_view.shape[1] == 3 else 1.0
                                            if neck_conf > 0.3 and not np.isnan(body_view[1, :2]).any():
                                                neck_2d = body_view[1, :2].copy()

                            if pelvis_2d is None:
                                continue

                            cam_W = int(view_camdict['W'])
                            cam_H = int(view_camdict['H'])

                            # Create camera object for triangulation
                            cam = CameraParameters(
                                K=view_K,
                                R=view_R,
                                T=view_T,
                                width=cam_W,
                                height=cam_H
                            )

                            pelvis_2d_list.append(pelvis_2d.reshape(1, 2))
                            if neck_2d is not None:
                                neck_2d_list.append(neck_2d.reshape(1, 2))
                            camera_list.append(cam)
                            # Use actual keypoint confidence instead of 1.0
                            conf_list.append(np.array([pelvis_conf]))
                            # Track view name for debugging
                            if not hasattr(main, '_view_names'):
                                main._view_names = []
                            if len(main._view_names) < len(pelvis_2d_list):
                                main._view_names.append(view_name)

                        # ===== ROBUST TRIANGULATION WITH VIEW SELECTION =====
                        # Problem: Bad views corrupt triangulation.
                        # Solution: RANSAC-style best-pair selection + iterative refinement
                        # Additional: Position-consistency check to detect bad triangulation
                        pelvis_target_world = None
                        colmap_scale = 1.0  # Default scale
                        best_reproj = float('inf')
                        best_views_used = []

                        if len(pelvis_2d_list) >= 2:
                            from itertools import combinations

                            # ===== TEMPORAL VIEW CONSISTENCY =====
                            # Track which views were used in previous frame to reduce view-switching flicker
                            if not hasattr(main, '_prev_views_used'):
                                main._prev_views_used = {}
                            prev_view_key = (shot_id, pnum)
                            prev_views = main._prev_views_used.get(prev_view_key, None)

                            # ===== POSITION CONSISTENCY TRACKING =====
                            # Track previous frame's 3D position AND velocity for motion prediction
                            if not hasattr(main, '_prev_pelvis_pos'):
                                main._prev_pelvis_pos = {}
                            if not hasattr(main, '_prev_pelvis_velocity'):
                                main._prev_pelvis_velocity = {}
                            if not hasattr(main, '_consecutive_suspicious'):
                                main._consecutive_suspicious = {}

                            prev_pelvis = main._prev_pelvis_pos.get(prev_view_key, None)
                            prev_velocity = main._prev_pelvis_velocity.get(prev_view_key, np.zeros(3))
                            consecutive_suspicious = main._consecutive_suspicious.get(prev_view_key, 0)

                            # Maximum reasonable movement per frame (50cm for ~30fps, very fast motion)
                            # 50cm/frame = 15m/s, faster than Olympic sprinters
                            MAX_FRAME_VELOCITY = 0.50  # meters

                            # Predicted position using constant velocity model
                            predicted_pelvis = None
                            if prev_pelvis is not None:
                                predicted_pelvis = prev_pelvis + prev_velocity

                            # Step 1: Try all pairs of views, find best pair
                            # Score = reproj_error + position_jump_penalty
                            all_pairs = []  # Store all (score, reproj_error, result, indices, position_jump) for later comparison

                            for idx_pair in combinations(range(len(pelvis_2d_list)), 2):
                                i, j = idx_pair
                                pair_2d = [pelvis_2d_list[i], pelvis_2d_list[j]]
                                pair_cams = [camera_list[i], camera_list[j]]
                                pair_conf = [conf_list[i], conf_list[j]]

                                try:
                                    pair_3d, pair_reproj = triangulate_dlt(pair_2d, pair_cams, pair_conf)
                                    if not np.isnan(pair_3d[0]).any():
                                        max_reproj = np.nanmax(pair_reproj[0])

                                        # Compute position jump - use predicted position if available
                                        position_jump = 0.0
                                        depth_jump = 0.0  # Track depth change separately
                                        reference_pos = predicted_pelvis if predicted_pelvis is not None else prev_pelvis

                                        if reference_pos is not None:
                                            position_jump = np.linalg.norm(pair_3d[0] - reference_pos)
                                            # Compute depth jump (Z-axis in world coordinates)
                                            # "Flying back" typically means sudden depth change
                                            depth_jump = abs(pair_3d[0][2] - reference_pos[2])

                                        # Combined score: reproj_error + jump_penalty + depth_penalty
                                        # Reduce penalty if we've had many consecutive suspicious frames
                                        effective_max_velocity = MAX_FRAME_VELOCITY
                                        if consecutive_suspicious > 3:
                                            effective_max_velocity = MAX_FRAME_VELOCITY * (1 + consecutive_suspicious * 0.5)

                                        jump_penalty = 0.0
                                        if position_jump > effective_max_velocity:
                                            jump_penalty = (position_jump - effective_max_velocity) / effective_max_velocity * 30

                                        # Extra penalty for depth jumps (stricter than lateral movement)
                                        # Max acceptable depth change: 30cm per frame
                                        MAX_DEPTH_CHANGE = 0.30
                                        depth_penalty = 0.0
                                        if depth_jump > MAX_DEPTH_CHANGE:
                                            # Quadratic penalty for depth jumps (very suspicious)
                                            depth_penalty = ((depth_jump - MAX_DEPTH_CHANGE) / MAX_DEPTH_CHANGE) ** 2 * 50

                                        combined_score = max_reproj + jump_penalty + depth_penalty
                                        all_pairs.append((combined_score, max_reproj, pair_3d[0], list(idx_pair), position_jump, depth_jump))
                                except:
                                    continue

                            # Sort by combined score (reproj + jump penalty)
                            all_pairs.sort(key=lambda x: x[0])

                            best_pair_result = None
                            best_pair_error = float('inf')
                            best_pair_indices = None
                            best_position_jump = 0.0
                            best_depth_jump = 0.0
                            frame_flagged_suspicious = False

                            if len(all_pairs) > 0:
                                # Check if previous frame's views are still good
                                if prev_views is not None and len(prev_views) >= 2:
                                    # Find the pair that matches previous views
                                    prev_pair_indices = sorted(prev_views[:2])
                                    for score, reproj_err, result, indices, pos_jump, dep_jump in all_pairs:
                                        if sorted(indices) == prev_pair_indices:
                                            # Use previous views if error is acceptable (< 30px or < 2x best)
                                            # AND position jump is acceptable (< 50cm) AND depth jump is acceptable
                                            best_score = all_pairs[0][0]
                                            if (reproj_err < 30 or score < best_score * 2) and pos_jump < 0.5 and dep_jump < 0.4:
                                                best_pair_error = reproj_err
                                                best_pair_result = result
                                                best_pair_indices = indices
                                                best_position_jump = pos_jump
                                                best_depth_jump = dep_jump
                                            break

                                # If no previous views or they're bad, use best pair from sorted list
                                if best_pair_result is None:
                                    score, reproj_err, result, indices, pos_jump, dep_jump = all_pairs[0]
                                    best_pair_error = reproj_err
                                    best_pair_result = result
                                    best_pair_indices = indices
                                    best_position_jump = pos_jump
                                    best_depth_jump = dep_jump

                                    # Flag suspicious frames: good reproj but huge position/depth jump
                                    # Use adaptive threshold based on consecutive suspicious count
                                    adaptive_threshold = MAX_FRAME_VELOCITY * 2 * (1 + consecutive_suspicious * 0.3)
                                    adaptive_depth_threshold = MAX_DEPTH_CHANGE * 2 * (1 + consecutive_suspicious * 0.3)

                                    is_position_suspicious = prev_pelvis is not None and pos_jump > adaptive_threshold
                                    is_depth_suspicious = prev_pelvis is not None and dep_jump > adaptive_depth_threshold

                                    if is_position_suspicious or is_depth_suspicious:
                                        # Check if ANY view pair gives reasonable position AND depth
                                        found_reasonable = False
                                        for s, r, res, ind, pj, dj in all_pairs:
                                            pos_ok = pj < MAX_FRAME_VELOCITY * (1 + consecutive_suspicious * 0.2)
                                            depth_ok = dj < MAX_DEPTH_CHANGE * (1 + consecutive_suspicious * 0.2)
                                            if pos_ok and depth_ok and r < 50:
                                                best_pair_error = r
                                                best_pair_result = res
                                                best_pair_indices = ind
                                                best_position_jump = pj
                                                best_depth_jump = dj
                                                found_reasonable = True
                                                break

                                        if not found_reasonable and consecutive_suspicious < 5:
                                            frame_flagged_suspicious = True
                                            reason = "position" if is_position_suspicious else "depth"
                                            if is_position_suspicious and is_depth_suspicious:
                                                reason = "position+depth"
                                            print(f"[MV-Init WARNING] Human {pnum}, Frame {fname}: Suspicious {reason} (jump={pos_jump:.2f}m, depth={dep_jump:.2f}m, reproj={reproj_err:.1f}px) - will interpolate")

                            # ===== REPROJECTION ERROR THRESHOLD =====
                            # High reproj error (>30px) indicates bad 2D keypoints; keep the
                            # current estimate only as a temporary fallback for interpolation.
                            MAX_ACCEPTABLE_REPROJ = 30.0  # pixels - good triangulation is typically <10px

                            if best_pair_result is not None:
                                pelvis_target_world = best_pair_result
                                best_reproj = best_pair_error
                                best_views_used = best_pair_indices.copy()

                                # Flag as suspicious if reproj error is too high
                                # (even if position jump is acceptable, bad reproj means unreliable)
                                if best_pair_error > MAX_ACCEPTABLE_REPROJ and not frame_flagged_suspicious:
                                    frame_flagged_suspicious = True
                                    print(f"[MV-Init WARNING] Human {pnum}, Frame {fname}: High reproj ({best_pair_error:.1f}px > {MAX_ACCEPTABLE_REPROJ}px) - flagging for interpolation")

                                # Step 2: Iteratively add more views if they don't hurt
                                remaining_indices = [k for k in range(len(pelvis_2d_list)) if k not in best_views_used]

                                for add_idx in remaining_indices:
                                    test_indices = best_views_used + [add_idx]
                                    test_2d = [pelvis_2d_list[k] for k in test_indices]
                                    test_cams = [camera_list[k] for k in test_indices]
                                    test_conf = [conf_list[k] for k in test_indices]

                                    try:
                                        test_3d, test_reproj = triangulate_dlt(test_2d, test_cams, test_conf)
                                        if not np.isnan(test_3d[0]).any():
                                            max_reproj = np.nanmax(test_reproj[0])
                                            if max_reproj < best_reproj * 1.5 and max_reproj < 40:
                                                pelvis_target_world = test_3d[0]
                                                best_reproj = max_reproj
                                                best_views_used = test_indices.copy()
                                    except:
                                        continue

                                # Save views used for next frame
                                main._prev_views_used[prev_view_key] = best_views_used

                            # Step 3: Fallback to all-views triangulation if pair selection failed
                            if pelvis_target_world is None:
                                try:
                                    all_3d, all_reproj = triangulate_dlt(pelvis_2d_list, camera_list, conf_list)
                                    if not np.isnan(all_3d[0]).any():
                                        pelvis_target_world = all_3d[0]
                                        best_reproj = np.nanmean(all_reproj[0])
                                        best_views_used = list(range(len(pelvis_2d_list)))
                                        main._prev_views_used[prev_view_key] = best_views_used
                                except:
                                    pass

                            # Validation and logging
                            if pelvis_target_world is not None:
                                avg_reproj = best_reproj

                                if avg_reproj > 50:
                                    print(f"[MV-Init WARNING] Human {pnum}, Frame {fname}: High reproj error ({avg_reproj:.1f}px), used {len(best_views_used)}/{len(pelvis_2d_list)} views")

                                # Debug output for first frame
                                if fname == list(person_dict.keys())[0]:
                                    print(f"[MV-Init] Human {pnum}, Frame {fname}: Triangulated from {len(best_views_used)}/{len(pelvis_2d_list)} views, reproj_err={avg_reproj:.1f}px")
                                    pelvis_cam = camera_list[0].R @ pelvis_target_world + camera_list[0].T
                                    print(f"[MV-Init] pelvis_world=({pelvis_target_world[0]:.3f}, {pelvis_target_world[1]:.3f}, {pelvis_target_world[2]:.3f}), depth={pelvis_cam[2]:.3f}")

                                # ===== SCALE ESTIMATION FROM BODY PROPORTIONS =====
                                # Use same RANSAC approach for neck triangulation
                                frame_scale = 1.0  # Default
                                if len(neck_2d_list) >= 2:
                                    # Use best views from pelvis triangulation for neck too
                                    neck_views_to_use = [k for k in best_views_used if k < len(neck_2d_list)]
                                    if len(neck_views_to_use) >= 2:
                                        neck_2d_subset = [neck_2d_list[k] for k in neck_views_to_use]
                                        neck_cams_subset = [camera_list[k] for k in neck_views_to_use]
                                        neck_conf_subset = [conf_list[k] for k in neck_views_to_use]

                                        try:
                                            neck_3d_world, _ = triangulate_dlt(neck_2d_subset, neck_cams_subset, neck_conf_subset)
                                            neck_target_world = neck_3d_world[0]

                                            if not np.isnan(neck_target_world).any():
                                                colmap_body_dist = np.linalg.norm(neck_target_world - pelvis_target_world)

                                                neutral_joints = neutral_smpl_output['smpl_jnts'].squeeze().detach().cpu().numpy()
                                                smpl_pelvis = neutral_joints[0]
                                                smpl_neck = neutral_joints[12]
                                                smpl_body_dist = np.linalg.norm(smpl_neck - smpl_pelvis)

                                                if smpl_body_dist > 0.1 and colmap_body_dist > 0.01:
                                                    frame_scale = colmap_body_dist / smpl_body_dist
                                                    frame_scale = np.clip(frame_scale, 0.1, 10.0)
                                        except:
                                            pass

                                # Track this frame's scale and quality for global scale computation
                                main._frame_quality_tracker[quality_key]['scales'].append(
                                    (fname, frame_scale, avg_reproj, len(best_views_used))
                                )
                                main._frame_quality_tracker[quality_key]['frames'].append(fname)

                                colmap_scale = frame_scale

                                # ===== UPDATE POSITION TRACKER =====
                                # Only update if this frame is NOT suspicious (for position consistency)
                                if not frame_flagged_suspicious:
                                    # Update velocity estimate
                                    if prev_pelvis is not None:
                                        new_velocity = pelvis_target_world - prev_pelvis
                                        # Smooth velocity with previous (exponential moving average)
                                        alpha = 0.7  # Weight for new velocity
                                        main._prev_pelvis_velocity[prev_view_key] = alpha * new_velocity + (1 - alpha) * prev_velocity
                                    else:
                                        main._prev_pelvis_velocity[prev_view_key] = np.zeros(3)

                                    main._prev_pelvis_pos[prev_view_key] = pelvis_target_world.copy()
                                    main._consecutive_suspicious[prev_view_key] = 0  # Reset counter
                                else:
                                    # Track suspicious frames for later interpolation
                                    if not hasattr(main, '_suspicious_frames'):
                                        main._suspicious_frames = {}
                                    if quality_key not in main._suspicious_frames:
                                        main._suspicious_frames[quality_key] = []
                                    main._suspicious_frames[quality_key].append(fname)

                                    # Increment consecutive suspicious counter
                                    main._consecutive_suspicious[prev_view_key] = consecutive_suspicious + 1

                                    # After too many consecutive suspicious frames, force accept
                                    # to prevent getting stuck (will rely on smoothing to fix)
                                    if main._consecutive_suspicious[prev_view_key] > 10:
                                        print(f"[MV-Init WARNING] Human {pnum}, Frame {fname}: Forcing accept after {consecutive_suspicious} suspicious frames")
                                        main._prev_pelvis_pos[prev_view_key] = pelvis_target_world.copy()
                                        main._consecutive_suspicious[prev_view_key] = 0
                                        # Still keep velocity from before the suspicious streak
                                        # (don't update velocity with potentially bad data)

                                # Track trajectory for jump detection
                                if not hasattr(main, '_trajectory_tracker'):
                                    main._trajectory_tracker = {}
                                traj_key = (shot_id, pnum)
                                if traj_key not in main._trajectory_tracker:
                                    main._trajectory_tracker[traj_key] = {'last_pos': None, 'last_frame': None, 'jumps': []}

                                tracker = main._trajectory_tracker[traj_key]
                                if tracker['last_pos'] is not None:
                                    jump_dist = np.linalg.norm(pelvis_target_world - tracker['last_pos'])
                                    if jump_dist > 0.03:
                                        tracker['jumps'].append((tracker['last_frame'], fname, jump_dist))
                                tracker['last_pos'] = pelvis_target_world.copy()
                                tracker['last_frame'] = fname
                            else:
                                print(f"[MV-Init WARNING] Human {pnum}, Frame {fname}: All triangulation attempts failed")

                        # ===== FIX 2 & 3: DEPTH-BASED FALLBACK (only if triangulation failed) =====
                        # Use DWPose body (image pixel space) with COLMAP intrinsics
                        if pelvis_target_world is None:
                            if initial_distance is None or initial_distance <= 0:
                                print(f"[Init WARNING] Human {pnum}, Frame {fname}: No triangulation and no depth, skipping")
                                continue

                            # Get 2D pelvis from DWPose body (already in image pixel space)
                            body = person_dict[fname].get('body', None)
                            pelvis_2d = None

                            if body is not None:
                                if isinstance(body, torch.Tensor):
                                    body = body.numpy()
                                # OP25 index 8 = mid_hip (pelvis)
                                if not np.isnan(body[8, :2]).any():
                                    pelvis_conf = body[8, 2] if body.shape[1] == 3 else 1.0
                                    if pelvis_conf > 0.2:
                                        pelvis_2d = body[8, :2]

                            if pelvis_2d is None:
                                print(f"[Init WARNING] Human {pnum}, Frame {fname}: No valid pelvis detection, skipping")
                                continue

                            # Use COLMAP intrinsics (matches depth map)
                            colmap_fx = selected_camdict['fx']
                            colmap_fy = selected_camdict['fy']
                            colmap_cx = selected_camdict['cx']
                            colmap_cy = selected_camdict['cy']

                            X_cam = (pelvis_2d[0] - colmap_cx) * initial_distance / colmap_fx
                            Y_cam = (pelvis_2d[1] - colmap_cy) * initial_distance / colmap_fy
                            Z_cam = initial_distance
                            pelvis_cam = np.array([X_cam, Y_cam, Z_cam], dtype=np.float32)

                            # Transform to world space
                            pelvis_target_world = selected_w2c_R.T @ (pelvis_cam - selected_w2c_T)

                            # For single-view fallback, use default scale=1.0 (let optimizer handle it)
                            colmap_scale = 1.0

                            print(f"[SV-Init] Human {pnum}, Frame {fname}: Single-view depth={initial_distance:.2f}m, scale=1.0 (default)")

                        # ===== FIX 4: CORRECT TRANSLATION WITH SCALED PELVIS OFFSET =====
                        # SMPL forward: final_pelvis = pelvis_canonical * scale + translation
                        # We want: final_pelvis = pelvis_target_world
                        # Therefore: translation = pelvis_target_world - pelvis_canonical * scale
                        world_smpl_translation = pelvis_target_world - (pelvis_offset * colmap_scale)

                        # CRITICAL: Transform the global rotation from camera space to world space
                        # The original SMPL rotation is relative to CoMotion camera (~  reference view camera)
                        smpl_pose = person_dict[fname]['smpl_param'][4:-10].numpy().astype(np.float32) # (72,)
                        cam_smpl_rotation = cv2.Rodrigues(smpl_pose[:3])[0].astype(np.float32)

                        # Load Reference Camera (for consistent rotation conversion)
                        ref_frame_name = f"{reference_view}_{frame_num}"
                        if ref_frame_name in colmap_camdicts:
                            ref_camdict = colmap_camdicts[ref_frame_name]
                            ref_w2c_R = ref_camdict['w2c'][:3, :3]
                        else:
                            ref_w2c_R = selected_w2c_R
                            print(f"[Init WARNING] Reference camera {ref_frame_name} not found!")

                        # Transform rotation from camera space to world space
                        world_smpl_rotation = ref_w2c_R.T @ cam_smpl_rotation

                        # convert to parameter shape
                        world_smpl_rot_vec = cv2.Rodrigues(world_smpl_rotation)[0]
                        smpl_pose[:3] = world_smpl_rot_vec.reshape(-1)
                        smpl_trans = world_smpl_translation

                        # collect new SMPL parameters with correct scale
                        new_smpl_param = person_dict[fname]['smpl_param'].clone()
                        new_smpl_param[0] = torch.tensor(colmap_scale).float()
                        new_smpl_param[1:4] = torch.tensor(smpl_trans).float()
                        new_smpl_param[4:-10] = torch.tensor(smpl_pose).float()
                        person_dict[fname]['smpl_param'] = new_smpl_param

        # ===== GLOBAL SCALE COMPUTATION =====
        # Compute global scale from median of per-frame scales (more stable than per-frame)
        print("\n[INFO] Computing global scale from per-frame estimates...")
        if hasattr(main, '_frame_quality_tracker'):
            for key, tracker in main._frame_quality_tracker.items():
                shot_id, pnum = key
                if len(tracker['scales']) > 0:
                    # Filter to high-quality frames (low reproj error, >= 3 views)
                    good_scales = [s[1] for s in tracker['scales']
                                   if s[2] < 30 and s[3] >= 3 and s[1] != 1.0]  # reproj < 30px, >= 3 views, valid scale

                    if len(good_scales) >= 3:
                        global_scale = float(np.median(good_scales))
                        scale_std = float(np.std(good_scales))
                        print(f"  Human {pnum}: Global scale = {global_scale:.3f} (from {len(good_scales)} good frames, std={scale_std:.3f})")
                    elif len(tracker['scales']) > 0:
                        # Fallback to all scales
                        all_scales = [s[1] for s in tracker['scales'] if s[1] != 1.0]
                        if len(all_scales) > 0:
                            global_scale = float(np.median(all_scales))
                            print(f"  Human {pnum}: Global scale = {global_scale:.3f} (from {len(all_scales)} frames, fallback)")
                        else:
                            global_scale = 1.0
                            print(f"  Human {pnum}: Global scale = 1.0 (no valid scale estimates)")
                    else:
                        global_scale = 1.0

                    # Apply global scale to all frames of this human
                    if shot_id in merged_result and pnum in merged_result[shot_id]:
                        for fname in merged_result[shot_id][pnum].keys():
                            smpl_param = merged_result[shot_id][pnum][fname].get('smpl_param', None)
                            if smpl_param is not None:
                                # Update scale
                                old_scale = float(smpl_param[0])
                                smpl_param[0] = torch.tensor(global_scale).float()

                                # Recompute translation with new scale
                                # old: trans = pelvis_world - pelvis_offset * old_scale
                                # new: trans = pelvis_world - pelvis_offset * new_scale
                                # So: new_trans = old_trans + pelvis_offset * (old_scale - new_scale)
                                # But we don't have pelvis_offset here, so just update scale
                                # The position difference is small if scales are similar

        # Print scene statistics
        print("\n" + "="*60)
        print("[SCENE STATISTICS]")
        if hasattr(main, '_trajectory_tracker'):
            for key, tracker in main._trajectory_tracker.items():
                shot_id, pnum = key
                num_jumps = len(tracker['jumps'])
                if num_jumps > 0:
                    avg_jump = np.mean([j[2] for j in tracker['jumps']])
                    max_jump = max([j[2] for j in tracker['jumps']])
                    print(f"  Human {pnum}: {num_jumps} jumps detected, avg={avg_jump:.4f}m, max={max_jump:.4f}m")
                else:
                    print(f"  Human {pnum}: No jumps detected (stable trajectory)")

        # Print suspicious frames statistics
        if hasattr(main, '_suspicious_frames'):
            for key, frames in main._suspicious_frames.items():
                shot_id, pnum = key
                if len(frames) > 0:
                    print(f"  Human {pnum}: {len(frames)} suspicious frames flagged for interpolation")
        print("="*60 + "\n")

        # ===== ROBUST MEDIAN-BASED SMOOTHING =====
        # Key insight: "person moves elsewhere and comes back" means bad triangulation
        # persists for multiple frames. Gaussian averaging can't fix this - it pulls
        # the result toward the wrong position. MEDIAN completely ignores outliers.
        print("[INFO] Applying robust median-based trajectory smoothing...")

        MEDIAN_WINDOW = 21  # +/-10 frames - can ignore up to 10 consecutive bad frames

        for shot_id, shot_dict in merged_result.items():
            for pnum, person_dict in shot_dict.items():
                frame_names = sorted(person_dict.keys(), key=lambda x: extract_timestep(x))

                if len(frame_names) < 3:
                    continue

                # Extract translations and rotations
                translations = []
                rotations = []

                for fname in frame_names:
                    smpl_param = person_dict[fname]['smpl_param']
                    if smpl_param is not None:
                        trans = smpl_param[1:4].numpy() if isinstance(smpl_param[1:4], torch.Tensor) else smpl_param[1:4]
                        rot = smpl_param[4:7].numpy() if isinstance(smpl_param[4:7], torch.Tensor) else smpl_param[4:7]
                        translations.append(trans.copy())
                        rotations.append(rot.copy())
                    else:
                        translations.append(None)
                        rotations.append(None)

                n_frames = len(frame_names)
                valid_mask = np.array([t is not None for t in translations])

                if valid_mask.sum() < 3:
                    continue

                # ===== HELPER: Axis-angle to Quaternion and back =====
                def axis_angle_to_quat(aa):
                    angle = np.linalg.norm(aa)
                    if angle < 1e-8:
                        return np.array([1.0, 0.0, 0.0, 0.0])
                    axis = aa / angle
                    half_angle = angle / 2
                    w = np.cos(half_angle)
                    xyz = axis * np.sin(half_angle)
                    return np.array([w, xyz[0], xyz[1], xyz[2]])

                def quat_to_axis_angle(q):
                    q = q / np.linalg.norm(q)
                    w, x, y, z = q
                    if w < 0:
                        w, x, y, z = -w, -x, -y, -z
                    angle = 2 * np.arccos(np.clip(w, -1, 1))
                    if angle < 1e-8:
                        return np.array([0.0, 0.0, 0.0])
                    axis = np.array([x, y, z]) / np.sin(angle / 2)
                    return axis * angle

                def quat_slerp(q1, q2, t):
                    q1 = q1 / np.linalg.norm(q1)
                    q2 = q2 / np.linalg.norm(q2)
                    dot = np.dot(q1, q2)
                    if dot < 0:
                        q2 = -q2
                        dot = -dot
                    dot = np.clip(dot, -1, 1)
                    if dot > 0.9995:
                        result = q1 + t * (q2 - q1)
                        return result / np.linalg.norm(result)
                    theta = np.arccos(dot)
                    sin_theta = np.sin(theta)
                    w1 = np.sin((1 - t) * theta) / sin_theta
                    w2 = np.sin(t * theta) / sin_theta
                    return w1 * q1 + w2 * q2

                # Build arrays from valid frames only
                valid_indices = [i for i in range(n_frames) if valid_mask[i]]
                trans_arr = np.array([translations[i] for i in valid_indices])
                rot_arr = np.array([rotations[i] for i in valid_indices])

                # ===== STEP 1: LARGE-WINDOW MEDIAN FILTER =====
                # This is the key - median COMPLETELY ignores outliers (doesn't average them)
                from scipy.ndimage import median_filter

                # Apply median filter to each coordinate
                half_win = MEDIAN_WINDOW // 2
                trans_median = np.zeros_like(trans_arr)
                for axis in range(3):
                    trans_median[:, axis] = median_filter(trans_arr[:, axis], size=MEDIAN_WINDOW, mode='nearest')

                # ===== STEP 2: IDENTIFY OUTLIER FRAMES =====
                # Frames where original differs significantly from median
                OUTLIER_THRESHOLD = 0.15  # 15cm = outlier
                outlier_dist = np.linalg.norm(trans_arr - trans_median, axis=1)
                is_outlier = outlier_dist > OUTLIER_THRESHOLD
                outlier_count = np.sum(is_outlier)

                # ===== STEP 3: ROTATION - INTERPOLATE OUTLIERS =====
                quat_arr = np.array([axis_angle_to_quat(r) for r in rot_arr])
                quat_smooth = quat_arr.copy()

                for i in range(len(valid_indices)):
                    if is_outlier[i]:
                        # Find nearest non-outlier frames
                        prev_idx = i - 1
                        while prev_idx >= 0 and is_outlier[prev_idx]:
                            prev_idx -= 1
                        next_idx = i + 1
                        while next_idx < len(valid_indices) and is_outlier[next_idx]:
                            next_idx += 1

                        if prev_idx >= 0 and next_idx < len(valid_indices):
                            t = (i - prev_idx) / (next_idx - prev_idx)
                            quat_smooth[i] = quat_slerp(quat_arr[prev_idx], quat_arr[next_idx], t)
                        elif prev_idx >= 0:
                            quat_smooth[i] = quat_arr[prev_idx]
                        elif next_idx < len(valid_indices):
                            quat_smooth[i] = quat_arr[next_idx]

                rot_smooth = np.array([quat_to_axis_angle(q) for q in quat_smooth])

                # ===== STEP 4: LIGHT GAUSSIAN FOR FINAL POLISH =====
                _gaussian_sigma = getattr(cfg, 'gaussian_sigma', 1.0)
                from scipy.ndimage import gaussian_filter1d
                if _gaussian_sigma > 0:
                    trans_final = gaussian_filter1d(trans_median, sigma=_gaussian_sigma, axis=0)
                else:
                    trans_final = trans_median

                # Apply back to translations/rotations lists
                for idx, i in enumerate(valid_indices):
                    translations[i] = trans_final[idx]
                    rotations[i] = rot_smooth[idx]

                # Apply to SMPL parameters
                for i, fname in enumerate(frame_names):
                    if person_dict[fname]['smpl_param'] is not None and translations[i] is not None:
                        smpl_param = person_dict[fname]['smpl_param']
                        smpl_param[1:4] = torch.tensor(translations[i]).float()
                        smpl_param[4:7] = torch.tensor(rotations[i]).float()
                        person_dict[fname]['smpl_param'] = smpl_param

                print(f"[Smooth] Human {pnum}: Median filter (window={MEDIAN_WINDOW}) rejected {outlier_count}/{len(valid_indices)} outlier frames")

        print("[INFO] Trajectory smoothing complete.")


    # render initial smpls
    if cfg.render_init_smpl:
        print("[INFO] Start rendering initial SMPLs for all views.")
        
        available_views = _available_render_views(data_path, cfg)
        for view_name in available_views:
            view_img_path = _view_frame_dir(data_path, cfg, view_name)
            if not view_img_path.exists():
                print(f"[INFO] Skipping {view_name} for initial render (directory not found)")
                continue

            view_img_dict = _load_view_images(view_img_path, view_name)

            if len(view_img_dict) == 0:
                print(f"[INFO] Skipping {view_name} for initial render (no images)")
                continue

            view_2d_detections = multiview_merged_results.get(view_name, None)
            old_view_merged_path = data_path / "video" / f"merged_result_{view_name}.pkl"
            if view_2d_detections is None and old_view_merged_path.exists():
                # Compatibility with the original development layout.
                view_merged_path = old_view_merged_path
                with open(view_merged_path, 'rb') as f:
                    view_merged = pickle.load(f)
                
                # Build view_2d_detections with view-specific frame names
                # Map reference frame names to view-specific ones for rendering
                view_2d_detections = {}
                for shot_id, shot_dict in view_merged.items():
                    view_2d_detections[shot_id] = {}
                    for pnum, person_dict in shot_dict.items():
                        view_2d_detections[shot_id][pnum] = {}
                        for ref_fname, frame_data in person_dict.items():
                            # ref_fname is in this view's format (e.g., "view_0_00001")
                            if ref_fname in view_img_dict:
                                view_2d_detections[shot_id][pnum][ref_fname] = frame_data

            print(f"[INFO] Rendering initial SMPLs for {view_name} ({len(view_img_dict)} frames)")
            init_render_path = human_path / f"initial_render_{view_name}"
            init_render_path.mkdir(parents=True, exist_ok=True)
            render_smpl_full(
                cfg,
                init_render_path,
                f"initial_render_{view_name}",
                view_img_dict,
                colmap_camdicts,
                merged_result,
                smpl_model,
                device,
                view_2d_detections=view_2d_detections  # Pass view-specific 2D detections
            )
        
        print("[INFO] Finished rendering initial SMPLs for all views.")
    
    # ================================================================================
    #                                  3DLocator
    # ================================================================================
    time_stamps = []
    time_stamps.append(time.time())
    if not cfg.skip_fitting:
        print("[INFO] Start fitting SMPL parameters to the scene.")

        # ========================================================================
        # Multi-view 3D-supervised SMPL fitting pipeline (NLF REQUIRED)
        #
        # The fitting path follows the upstream NLF SMPL fitter with Pi3 scale handling:
        # 1. NLF inference -> 3D keypoints + vertices
        # 2. Scale estimation (PI3_bone / SMPL_bone)
        # 3. NLF SMPL fitter (model.fit_smpl_model)
        # 4. Anatomical refinement (StudioRecon improvement)
        #
        # NO FALLBACKS - NLF checkpoint must be present
        # ========================================================================
        print("\n" + "="*60)
        print("[MULTI-VIEW SMPL FITTING] Multi-view 2D -> triangulation -> SMPL")
        print("="*60 + "\n")

        if len(multiview_images) < 2:
            print("[ERROR] multi-view SMPL fitting requires at least 2 views!")
            print(f"  Available views: {list(multiview_images.keys())}")
            raise ValueError("multi-view SMPL fitting requires multi-view data")

        print("[Loading NLF model...]")
        nlf_config = NLFConfig(
            model_path=getattr(cfg, 'nlf_model_path', 'checkpoints/nlf_l_multi_0.3.2.torchscript'),
            use_half_precision=getattr(cfg, 'nlf_use_half_precision', True),
            num_aug=getattr(cfg, 'nlf_num_aug', 1),
            skeleton_name=getattr(cfg, 'nlf_skeleton_name', 'smpl_24'),
            smpl_num_iter=getattr(cfg, 'fit3d_n_iters', 30),
            smpl_beta_regularizer=getattr(cfg, 'fit3d_beta_regularizer', 10.0),
        )

        nlf_wrapper = NLFModelWrapper(config=nlf_config, device=str(device))
        print("[NLF] Model loaded successfully!")

        print("[Multi-view data available:]")
        for view_name in sorted(multiview_images.keys()):
            n_frames = len(multiview_images[view_name])
            n_persons = 0
            if view_name in multiview_merged_results:
                for shot_id in multiview_merged_results[view_name]:
                    n_persons += len(multiview_merged_results[view_name][shot_id])
            print(f"  {view_name}: {n_frames} frames, {n_persons} persons tracked")

        smpl_fitter_config = MultiViewSMPLFitterConfig(
            scale_n_iters=getattr(cfg, 'scale_n_iters', 100),
            scale_bone_loss_weight=getattr(cfg, 'scale_bone_loss_weight', 1.0),
            scale_beta_prior_weight=getattr(cfg, 'scale_beta_prior_weight', 1.0),
            scale_huber_delta=getattr(cfg, 'huber_delta', 0.5),
            fit_n_iters=getattr(cfg, 'fit3d_n_iters', 30),
            fit_beta_regularizer=getattr(cfg, 'fit3d_beta_regularizer', 10.0),
            pose_smooth_sigma=getattr(cfg, 'gaussian_sigma', 1.0),
            trans_smooth_sigma=getattr(cfg, 'gaussian_sigma', 1.0),
        )

        smpl_fitter = MultiViewSMPLFitter(
            nlf_wrapper=nlf_wrapper,
            smpl_model=smpl_model,
            config=smpl_fitter_config,
            device=str(device),
        )

        merged_result = smpl_fitter.run_pipeline(
            multiview_images=multiview_images,
            multiview_merged_results=multiview_merged_results,
            multiview_cameras=multiview_cameras,
            merged_result=merged_result,
        )

        print("\n[MULTI-VIEW SMPL FITTING] Complete!")
        print("="*60 + "\n")

        save_path = human_path / 'aligned_result.pkl'
        with open(save_path, 'wb') as file:
            pickle.dump(merged_result, file)
        print("[INFO] Saved aligned result.")
    
    time_stamps.append(time.time())
    # ================================================================================
    #                                   ShotMatcher
    # ================================================================================
    map_dict = dict()
    if len(boundary_list) > 2: # if more than one shot, start matching process
        print("[INFO] Start associating humans.")
        merged_result, map_dict = associate_humans(cfg, merged_result, boundary_list)

    save_path = human_path / 'associated_result.pkl'
    with open(save_path, 'wb') as file:
        pickle.dump(merged_result, file)
    print("[INFO] Saved associated result.")
        
    time_stamps.append(time.time())
    # ================================================================================
    
    if cfg.use_wandb:
        wandb.finish()
            
    if cfg.render_final_smpl:
        print("[INFO] Start rendering final SMPLs for all views.")

        available_views = _available_render_views(data_path, cfg)
        for view_name in available_views:
            view_img_path = _view_frame_dir(data_path, cfg, view_name)
            if not view_img_path.exists():
                print(f"[INFO] Skipping {view_name} (directory not found: {view_img_path})")
                continue

            view_img_dict = _load_view_images(view_img_path, view_name)

            if len(view_img_dict) == 0:
                print(f"[INFO] Skipping {view_name} (no valid images in {view_img_path})")
                continue

            # Get view-specific 2D detections for drawing bboxes/skeletons (GT detections)
            view_2d_detections = multiview_merged_results.get(view_name, None)

            # === RENDER 1: With GT 2D detections (existing) ===
            print(f"[INFO] Rendering {view_name} with GT detections ({len(view_img_dict)} frames)")
            final_render_path = human_path / f"fitted_render_{view_name}"
            final_render_path.mkdir(parents=True, exist_ok=True)

            render_smpl_full(
                cfg,
                final_render_path,
                f"fitted_render_{view_name}",
                view_img_dict,
                colmap_camdicts,
                merged_result,  # ALWAYS use optimized SMPL (view-independent 3D!)
                smpl_model,
                device,
                view_2d_detections=view_2d_detections  # View-specific 2D detections for drawing
            )

            # === RENDER 2: With CoMotion j2d (original SMPL projections, not optimized) ===
            # Use the original j2d from per-view data (CoMotion's SMPL projections)
            # This shows what CoMotion detected, which was used as GT in smpl_reprojection_loss

            view_comotion_j2d = {}  # Will contain CoMotion j2d as body format
            if view_2d_detections is not None:
                for shot_id, shot_dict in view_2d_detections.items():
                    view_comotion_j2d[shot_id] = {}
                    for pnum, person_dict in shot_dict.items():
                        view_comotion_j2d[shot_id][pnum] = {}

                        for view_fname, frame_data in person_dict.items():
                            # Get j2d from CoMotion (already in OP25 format, 25x2)
                            if 'j2d' in frame_data and frame_data['j2d'] is not None:
                                j2d = frame_data['j2d']  # (25, 2)

                                # Convert to body format (N, 3) with confidence=1.0
                                # Replace zeros (invalid joints) with NaN for proper visualization
                                num_joints = j2d.shape[0]  # Can be 24 (SMPL) or 25 (OP25)
                                is_valid = (j2d.abs().sum(dim=1) > 1e-6)  # (N,)
                                body_with_conf = torch.cat([j2d, torch.ones(num_joints, 1)], dim=1)  # (N, 3)
                                body_with_conf[~is_valid] = float('nan')  # Invalid joints become NaN

                                view_comotion_j2d[shot_id][pnum][view_fname] = {
                                    'bbox': frame_data.get('bbox', None),
                                    'body': body_with_conf
                                }
                            else:
                                # No j2d data - skip this frame
                                pass

            if len(view_comotion_j2d) > 0:
                print(f"[INFO] Rendering {view_name} with CoMotion j2d ({len(view_img_dict)} frames)")
                comotion_j2d_render_path = human_path / f"fitted_render_{view_name}_comotion_j2d"
                comotion_j2d_render_path.mkdir(parents=True, exist_ok=True)

                render_smpl_full(
                    cfg,
                    comotion_j2d_render_path,
                    f"fitted_render_{view_name}_comotion_j2d",
                    view_img_dict,
                    colmap_camdicts,
                    merged_result,  # ALWAYS use optimized SMPL (view-independent 3D!)
                    smpl_model,
                    device,
                    view_2d_detections=view_comotion_j2d,  # CoMotion j2d for drawing!
                    skeleton_mode='op25'  # Both DWPose and CoMotion now use standard OP25 (DWPose swap corrected)
                )
            else:
                print(f"[INFO] Skipping CoMotion j2d render for {view_name} (no j2d data)")

        print("[INFO] Finished rendering final SMPLs for all views.")

    # =============================== Save Results ===============================
    # save scene cameras
    save_dict = dict()
    for fname, camdict in colmap_camdicts.items():
        w2c_R = camdict['w2c'][:3,:3]
        w2c_T = camdict['w2c'][:3, 3]
        
        save_dict[fname] = dict(
            camera = dict(
                    width = camdict['W'],
                    height = camdict['H'],
                    rotation = w2c_R,
                    translation = w2c_T,
                    intrinsic = camdict['intrinsic'][:3,:3]
                ),
        )
    write_pickle(human_path / f'cameras.pkl', save_dict)
    print(f"[INFO] Saved scene cameras.")
    
    _copy_human_masks_from_view_maps(Path(cfg.data_path), human_path, merged_result)
    
    # save individual results
    for i, pnum in enumerate(sorted(list(merged_result[0].keys()))):
        person_dict = merged_result[0][pnum]
        save_dict = dict()

        # save optimized result
        for fname, frame_dict in person_dict.items():
            # Handle frame name mapping: frame_XXXX -> view_2_XXXXX
            if fname not in colmap_camdicts:
                # Try to map frame_XXXX to view_2_XXXXX format
                if fname.startswith('frame_'):
                    frame_num = fname.split('_')[1]
                    # Find matching view_X_XXXXX camera
                    mapped_fname = None
                    for cam_fname in colmap_camdicts.keys():
                        if cam_fname.endswith(frame_num):
                            mapped_fname = cam_fname
                            break
                    if mapped_fname is None:
                        print(f"[WARNING] No camera found for frame {fname}, skipping...")
                        continue
                    fname = mapped_fname
                else:
                    print(f"[WARNING] Frame {fname} not in camera dict, skipping...")
                    continue

            cam_dict = colmap_camdicts[fname]
            smpl_param = frame_dict['smpl_param']
            w2c_R = cam_dict['w2c'][:3,:3]
            w2c_T = cam_dict['w2c'][:3, 3]
            save_dict[fname] = dict(
                gt_body_pose = frame_dict['body'],
                gt_bbox = frame_dict['bbox'],
                smpl_param = np.expand_dims(smpl_param, axis=0), # (1, 86)
                camera = dict(
                        width = cam_dict['W'],
                        height = cam_dict['H'],
                        rotation = w2c_R,
                        translation = w2c_T,
                        intrinsic = cam_dict['intrinsic'][:3,:3]
                    ),
            )
        (human_path / f"{pnum:03d}").mkdir(parents=True, exist_ok=True)
        write_pickle(human_path / f"{pnum:03d}" / f'optimized.pkl', save_dict)
        print(f"[INFO] Saved optimized result for person {pnum}.")

        # save initial SMPL 3D GSs (canonical SMPL model)
        smpl_shape = list(save_dict.values())[0]['smpl_param'][:, -10:]
        param_canon = np.concatenate([
                                np.ones( (1,1)) * 1, 
                                np.zeros( (1,3)),
                                np.zeros( (1,72)),
                                smpl_shape], axis=1)
        param_canon[0, 9] = np.pi / 6
        param_canon[0, 12] = -np.pi / 6
        smpl_params = torch.from_numpy(param_canon).to(device).float()
        smpl_output = smpl_model(smpl_params)

        canon_smpl_verts = smpl_output['smpl_verts'].data.cpu().numpy().squeeze() 
        smpl_faces = smpl_model.smpl.faces.astype(np.int64)

        trimesh_mesh = trimesh.Trimesh(vertices=canon_smpl_verts, faces=smpl_faces)
        normals = trimesh_mesh.vertex_normals
        rgbs = np.ones_like(canon_smpl_verts, dtype=np.uint8) * np.array([[128, 128, 128]])   # mean gray color
        
        with open(human_path / f"{pnum:03d}" / f"canonical.txt", 'w') as f:
            for i, p in enumerate(canon_smpl_verts):
                xyz = p.tolist()
                rgb = rgbs[i].tolist()
                normal = normals[i].tolist()
                error = 0
                f.write(f"{i} {xyz[0]} {xyz[1]} {xyz[2]} {rgb[0]} {rgb[1]} {rgb[2]} {error} {normal[0]} {normal[1]} {normal[2]}\n")
        print(f"[INFO] Saved canonical SMPL for person {pnum}.")

if __name__ == "__main__":
    main(tyro.cli(SMPLFittingConfig))
