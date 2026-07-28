import numpy as np
import cv2
import os

from pathlib import Path
from tqdm import tqdm

from studiorecon.utils.io_utils import read_pickle
from studiorecon.data.colmap_loader import read_extrinsics_binary, read_intrinsics_binary, read_extrinsics_text, read_intrinsics_text, read_points3D_binary, read_points3D_text, qvec2rotmat

def load_colmap_camdicts(colmap_dir: Path):
    try:
        cameras_extrinsic_file = (colmap_dir / "images.bin")
        cameras_intrinsic_file = (colmap_dir / "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = (colmap_dir / "images.txt")
        cameras_intrinsic_file = (colmap_dir / "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)
    
    cam_dicts = dict()
    cc_dicts = dict()
    for idx, key in enumerate(cam_extrinsics):
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width
    
        uid = intr.id
        R = (qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        fname = str(os.path.basename(extr.name).split(".")[0])

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[0]
            cx = intr.params[1]
            cy = intr.params[2]
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            cx = intr.params[2]
            cy = intr.params[3]
        else:
            raise NotImplementedError(f"Unsupported camera model: {intr.model}")

        K = np.eye(4, dtype=np.float32)
        K[0,0] = focal_length_x
        K[1,1] = focal_length_y
        K[0,2] = cx
        K[1,2] = cy

        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R
        w2c[:3, -1] = T

        cam_dicts[fname] = dict(
            fname=fname,
            H = height,
            W = width,
            cx = cx,
            cy = cy,
            fx = focal_length_x,
            fy = focal_length_y,
            w2c = w2c,
            intrinsic = K,
            projection = K @ w2c
        )

        # calculate cam_center
        c2w = np.eye(4)
        c2w[:3,:3] = R.T
        c2w[:3,3] = T
        w2c = np.linalg.inv(c2w)
        cc = w2c[:3, 3]
        cc_dicts[fname] = cc

    return cam_dicts, cc_dicts


def load_sfm_points(colmap_dir: Path, cam_center_dict: dict):
    bin_path = (colmap_dir / "points3D.bin")
    txt_path = (colmap_dir / "points3D.txt")
    try:
        xyz, rgb, _, normal = read_points3D_text(txt_path, cc_dict=cam_center_dict, get_normal=True)
    except:
        xyz, rgb, _ = read_points3D_binary(bin_path)

    return xyz, rgb

def prepare_data(data_dir, model_dir):
    data_dir = Path(data_dir)
    model_dir = Path(model_dir)
    clean_pose_dir = data_dir / "pose"
    if clean_pose_dir.exists():
        video_dir = clean_pose_dir
        per_view_root = clean_pose_dir / "per_view"
    else:
        video_dir = data_dir / "video"
        per_view_root = video_dir
    assert video_dir.exists()
    composite_dir = data_dir / "composite"
    assert composite_dir.exists()
    
    # load merged result
    merged_result_path = video_dir / "merged_result.pkl"
    assert merged_result_path.exists()
    merged_result = read_pickle(merged_result_path)
    print("Loaded merged result.")

    # load per-view merged results for multi-view 2D data
    view_merged_results = {}
    # Auto-detect available views from per-view merged result files
    available_view_names = sorted([
        f.stem.replace('merged_result_', '')
        for f in video_dir.glob('merged_result_view_*.pkl')
    ])
    if not available_view_names and (per_view_root / "view_0").exists():
        available_view_names = sorted([
            d.name
            for d in per_view_root.iterdir()
            if d.is_dir() and d.name.startswith("view_") and (d / "merged_result.pkl").exists()
        ])
    if not available_view_names:
        available_view_names = ['view_0', 'view_1', 'view_2', 'view_3']
    for view_name in available_view_names:
        view_merged_path = video_dir / f"merged_result_{view_name}.pkl"
        if not view_merged_path.exists():
            view_merged_path = per_view_root / view_name / "merged_result.pkl"
        if view_merged_path.exists():
            view_merged_results[view_name] = read_pickle(view_merged_path)

    if len(view_merged_results) > 0:
        print(f"Loaded {len(view_merged_results)} per-view merged results for multi-view 2D data.")
    
    # load aligned result if exists
    aligned_result_path = model_dir / "humans" / "aligned_result.pkl"
    if aligned_result_path.exists():
        aligned_result = read_pickle(aligned_result_path)
        print("Loaded aligned result.")
    else:
        aligned_result = None
        print("No aligned result found.")

    # load associated result if exists
    associated_result_path = model_dir / "humans" / "associated_result.pkl"
    if associated_result_path.exists():
        associated_result = read_pickle(associated_result_path)
        print("Loaded associated result.")
    else:
        associated_result = None
        print("No associated result found.")
    
    # load frames
    # Detect reference view from merged_result frame names (e.g., "view_2_00001" -> "view_2")
    # This ensures we use the same view that was used during SMPL merging
    reference_view = None
    for shot_dict in merged_result.values():
        for person_dict in shot_dict.values():
            for fname in person_dict.keys():
                # Extract view name from frame (e.g., "view_2_00001" -> "view_2")
                parts = fname.split('_')
                if len(parts) >= 3 and parts[0] == 'view':
                    reference_view = f"{parts[0]}_{parts[1]}"
                    break
            if reference_view:
                break
        if reference_view:
            break
    
    if reference_view is None:
        reference_view = 'view_3'  # Fallback
        print(f"[WARNING] Could not detect reference view from merged_result, using default: {reference_view}")
    else:
        print(f"[INFO] Detected reference view from merged_result: {reference_view}")
    
    reference_view_work = f'{reference_view}_work'
    img_dir = video_dir / reference_view_work / 'frames'
    if not img_dir.exists():
        img_dir = per_view_root / reference_view / 'frames'
    if not img_dir.exists():
        img_dir = video_dir / 'frames'

    img_dict = dict()
    for img_fname in sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))):
        img = cv2.imread(str(img_fname))
        # Frame filename already contains full name (e.g., "view_3_00001.png" or "frame_0001.jpg")
        fname = str(img_fname.stem)  # Just remove extension
        img_dict[fname] = img

    print(f"Loaded frames from {img_dir.relative_to(video_dir)}: {len(img_dict)} images")


    # Load per-frame depths aligned to the Pi3 scale.
    depth_dir = composite_dir / "depths" / "aligned"
    depth_dict = dict()
    all_depth_dict = dict()  # Load ALL aligned depths for multi-view
    if depth_dir.exists():
        for depth_fname in sorted(list(depth_dir.glob("*.npy"))):
            # Use stem to get filename without extension (e.g., "view_2_00001")
            idx = str(depth_fname.stem)
            # Also try removing "_aligned" suffix if present (for backward compatibility)
            if "_aligned" in idx:
                idx = idx.replace("_aligned", "")

            depth_map = np.load(str(depth_fname))
            # Ensure depth is 2D (H, W) - squeeze extra dimensions if present
            if depth_map.ndim == 3:
                depth_map = depth_map.squeeze()

            # Load ALL depths for multi-view
            all_depth_dict[idx] = depth_map

            # Also keep view_3 depths in depth_dict for backward compatibility
            if idx in img_dict.keys():
                depth_dict[idx] = depth_map

        print(f"Loaded aligned depth maps: {len(depth_dict)} depths (view_3), {len(all_depth_dict)} total depths (all views)")
    else:
        print("No aligned depth maps found - will skip depth-based initialization.")

    # load shot detection info
    boundary_list = []
    shot_change_path = video_dir / "shot_change.log"
    if not shot_change_path.exists() and (per_view_root / reference_view / "shot_change.log").exists():
        shot_change_path = per_view_root / reference_view / "shot_change.log"
    if shot_change_path.exists():
        with open(shot_change_path, 'r') as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                frame_boundary = int(line)
                boundary_list.append(frame_boundary)
    boundary_list.append(len(img_dict))
    print("Loaded shot detection info.")

    # load colmap cameras
    sfm_dir = composite_dir / "undistorted" / "sparse" / "0"
    assert sfm_dir.exists()
    cam_infos_unsorted, cam_center_dict = load_colmap_camdicts(sfm_dir)

    # For multi-view setup: Load ALL cameras and duplicate for all timesteps.
    #
    # IMPORTANT: Frame numbering is NOT guaranteed to be 0-indexed (many datasets start at 00001),
    # and SMPL fitting expects camera keys to match actual frame names (e.g., "view_3_00001").
    # So we generate per-view camera dicts using the actual observed frame names from depths/images,
    # not by assuming a numeric range.
    #
    # Extract base cameras for each view from COLMAP (typically one image per view from Pi3 timestep-0 export).
    base_cameras: dict = {}
    for fname, cam_dict in cam_infos_unsorted.items():
        parts = fname.split('_')
        if len(parts) >= 2 and parts[0] == 'view':
            view_name = f"{parts[0]}_{parts[1]}"  # "view_0", "view_1", etc.
            if view_name not in base_cameras:
                base_cameras[view_name] = cam_dict

    # Determine the exact frame-name set per view.
    # Prefer aligned depth keys (most reliable for "what frames exist"), fall back to loaded images.
    def get_view_frame_names(view_name: str) -> list[str]:
        names = sorted([k for k in all_depth_dict.keys() if k.startswith(view_name + "_")])
        if len(names) > 0:
            return names
        # Fallback: use whatever images we loaded for the reference view and swap prefix.
        # This assumes all views have the same frame indices (static multiview capture).
        if len(img_dict) > 0:
            swapped = []
            for k in sorted(img_dict.keys()):
                parts = k.split('_')
                if len(parts) >= 3 and parts[0] == 'view':
                    frame_num = parts[-1]
                    swapped.append(f"{view_name}_{frame_num}")
            if len(swapped) > 0:
                return swapped
        return []

    colmap_camdicts: dict = {}
    total_views = 0
    for view_name, base_cam in base_cameras.items():
        view_frames = get_view_frame_names(view_name)
        if len(view_frames) == 0:
            continue
        total_views += 1
        for fname in view_frames:
            cam_dict_copy = base_cam.copy()
            cam_dict_copy['fname'] = fname
            colmap_camdicts[fname] = cam_dict_copy

    print(f"Loaded colmap cameras: {len(colmap_camdicts)} cameras ({total_views} views, frame keys match data)")

    # load sfm points
    xyz, rgb = load_sfm_points(sfm_dir, cam_center_dict)
    print("Loaded sfm points.")

    # load peronal masks and depth maps
    # Use same directory structure as frames (multi-view vs single-view)
    mask_dir = video_dir / reference_view_work / 'personal_masks'
    if not mask_dir.exists():
        mask_dir = per_view_root / reference_view / 'personal_masks'
    if not mask_dir.exists():
        mask_dir = video_dir / 'personal_masks'

    mask_dicts = dict()
    depth_dicts = dict()
    
    for shot_id in range(len(boundary_list)):
        mask_dicts[shot_id] = dict()
        depth_dicts[shot_id] = dict()
    
    for personal_mask_dir in sorted(mask_dir.iterdir()):
        if personal_mask_dir.is_dir():
            person_masks = dict()
            person_depths = dict()
            shot_id = int(personal_mask_dir.name.split('_')[0])
            pnum = int(personal_mask_dir.name.split('_')[1])
            for mask_fname in tqdm(sorted(personal_mask_dir.glob("*.png")), desc=f"Loading individual depth - person {pnum}"):
                fname = str(mask_fname.name.split(".")[0])
                mask = cv2.imread(str(mask_fname), cv2.IMREAD_UNCHANGED)
                mask = mask / 255.0
                if (mask==0).all(): # if empty mask, skip
                    continue
                person_masks[fname] = mask
                if len(mask.shape)==3:
                    mask = mask[:, :, 0]

                # Only create person depth if depth is available for this frame
                if fname in depth_dict:
                    # Both depth and mask are 2D (H, W), multiply directly
                    person_depths[fname] = depth_dict[fname] * mask
                    person_depths[fname][mask==0.] = float('inf')
                # If no depth is available, the SMPL fitter skips that frame-depth term.

            mask_dicts[shot_id][pnum] = person_masks
            depth_dicts[shot_id][pnum] = person_depths
    print("Loaded personal masks and depth maps.")
    print(f"  depth_dicts keys (shot_ids): {list(depth_dicts.keys())}")
    for sid in depth_dicts.keys():
        print(f"    Shot {sid} has persons: {list(depth_dicts[sid].keys())}")

    # Extract multi-view 2D data for each human.
    multiview_2d_dict = {}  # {shot_id: {human_id: {frame_name: {view_name: {body, bbox, j2d}}}}}

    if len(view_merged_results) > 0:
        print("Extracting multi-view 2D data...")
        for shot_id in merged_result.keys():
            multiview_2d_dict[shot_id] = {}

            for human_id in merged_result[shot_id].keys():
                multiview_2d_dict[shot_id][human_id] = {}

                for frame_name, frame_data in merged_result[shot_id][human_id].items():
                    view_person_map = frame_data.get('view_person_map', {})

                    if len(view_person_map) == 0:
                        continue

                    frame_multiview = {}

                    for view_name, person_id in view_person_map.items():
                        if view_name not in view_merged_results:
                            continue

                        view_merged = view_merged_results[view_name]

                        # Navigate: view_merged[shot_id][person_id][frame_name]
                        if shot_id not in view_merged:
                            continue
                        if person_id not in view_merged[shot_id]:
                            continue

                        person_dict = view_merged[shot_id][person_id]

                        # CRITICAL: frame_name is in reference view format (e.g., view_2_00000)
                        # but we need to look up in this view's format (e.g., view_0_00000)
                        # Extract frame number and construct correct frame name
                        frame_parts = frame_name.split('_')
                        if len(frame_parts) >= 3 and frame_parts[0] == 'view':
                            frame_num = frame_parts[-1]  # e.g., "00000"
                            view_frame_name = f"{view_name}_{frame_num}"  # e.g., "view_0_00000"
                        else:
                            view_frame_name = frame_name  # Fallback for old format

                        if view_frame_name not in person_dict:
                            continue

                        view_frame_data = person_dict[view_frame_name]

                        # Extract 2D data
                        frame_multiview[view_name] = {
                            'body': view_frame_data.get('body', None),    # DWPose (25, 3)
                            'bbox': view_frame_data.get('bbox', None),    # BBox (4,)
                            'j2d': view_frame_data.get('j2d', None),      # CoMotion 2D (J, 2)
                            'j3d': view_frame_data.get('j3d', None),      # CoMotion 3D (J, 3) in camera space
                        }

                    if len(frame_multiview) > 0:
                        multiview_2d_dict[shot_id][human_id][frame_name] = frame_multiview

        print(f"  Extracted multi-view 2D data for {len(multiview_2d_dict[0])} humans")
    else:
        print("  No per-view merged results found - skipping multi-view 2D data")

    # Load multi-view data (images, masks, depths from all views)
    multiview_images = {}
    multiview_masks = {}
    multiview_depths = {}
    multiview_merged_results = {}

    # Auto-detect available views from work directories
    available_views = sorted([
        d.name.replace('_work', '')
        for d in video_dir.iterdir()
        if d.is_dir() and d.name.endswith('_work') and d.name.startswith('view_')
    ])
    if not available_views and per_view_root.exists():
        available_views = sorted([
            d.name
            for d in per_view_root.iterdir()
            if d.is_dir() and d.name.startswith("view_")
        ])
    if not available_views:
        available_views = ['view_0', 'view_1', 'view_2', 'view_3']
    print(f"  Auto-detected views for NLF: {available_views}")
    for view_name in available_views:
        view_work_dir = video_dir / f'{view_name}_work'
        if not view_work_dir.exists():
            view_work_dir = per_view_root / view_name

        # Load images for this view
        view_frames_dir = view_work_dir / 'frames'
        if view_frames_dir.exists():
            view_images = {}
            for img_fname in sorted(list(view_frames_dir.glob("*.jpg")) + list(view_frames_dir.glob("*.png"))):
                img = cv2.imread(str(img_fname))
                fname = str(img_fname.stem)  # e.g., "view_0_00001"
                view_images[fname] = img
            multiview_images[view_name] = view_images
            print(f"  Loaded {len(view_images)} images from {view_name}")

        # Load per-view merged result for 2D poses
        view_merged_path = video_dir / f"merged_result_{view_name}.pkl"
        if not view_merged_path.exists():
            view_merged_path = per_view_root / view_name / "merged_result.pkl"
        if view_merged_path.exists():
            multiview_merged_results[view_name] = read_pickle(view_merged_path)

        # Load masks for this view
        view_mask_dir = view_work_dir / 'personal_masks'
        if view_mask_dir.exists():
            view_mask_dicts = {shot_id: {} for shot_id in range(len(boundary_list))}

            for personal_mask_dir in sorted(view_mask_dir.iterdir()):
                if personal_mask_dir.is_dir():
                    person_masks = {}
                    shot_id = int(personal_mask_dir.name.split('_')[0])
                    pnum = int(personal_mask_dir.name.split('_')[1])

                    for mask_fname in sorted(personal_mask_dir.glob("*.png")):
                        fname = str(mask_fname.stem)  # e.g., "view_0_00001"
                        mask = cv2.imread(str(mask_fname), cv2.IMREAD_UNCHANGED)
                        mask = mask / 255.0
                        if not (mask == 0).all():
                            person_masks[fname] = mask

                    if len(person_masks) > 0:
                        view_mask_dicts[shot_id][pnum] = person_masks

            multiview_masks[view_name] = view_mask_dicts
            print(f"  Loaded masks from {view_name}")

        # Extract full-scene depth maps for this view (will be masked per-person during training)
        view_depths = {}
        for fname, depth in all_depth_dict.items():  # Use all_depth_dict instead of depth_dict
            if fname.startswith(view_name):
                view_depths[fname] = depth

        if len(view_depths) > 0:
            multiview_depths[view_name] = view_depths
            print(f"  Loaded {len(view_depths)} depth maps from {view_name}")

    # Load multi-view cameras (organize colmap_camdicts by view)
    multiview_cameras = {}
    for view_name in available_views:
        view_cameras = {}
        for fname, cam_dict in colmap_camdicts.items():
            if fname.startswith(view_name):
                view_cameras[fname] = cam_dict
        if len(view_cameras) > 0:
            multiview_cameras[view_name] = view_cameras
            print(f"  Loaded {len(view_cameras)} cameras from {view_name}")

    print(f"Loaded multi-view data for {len(multiview_images)} views")

    return {
        "merged": merged_result,
        "aligned": aligned_result,
        "associated": associated_result,
        "images": img_dict,
        "masks": mask_dicts,
        "depths": depth_dicts,
        "colmap": colmap_camdicts,
        "boundary": boundary_list,
        "sfm_points": (xyz, rgb),
        "multiview_2d": multiview_2d_dict,
        "multiview_images": multiview_images,
        "multiview_masks": multiview_masks,
        "multiview_depths": multiview_depths,
        "multiview_merged_results": multiview_merged_results,
        "multiview_cameras": multiview_cameras,
    }
