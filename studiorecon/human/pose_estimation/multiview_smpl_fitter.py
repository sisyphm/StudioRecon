"""
Multi-view SMPL fitting for StudioRecon.

This module implements the paper path for 3D-supervised SMPL acquisition, with
multi-person handling using StudioRecon's view_person_map for cross-view association.

Pipeline:
1. Extract cross-view human tracks from view_person_map.
2. Run NLF keypoint detection for each visible human in each view.
3. Triangulate multi-view keypoints into world-space 3D supervision.
4. Repair temporal keypoint outliers before SMPL fitting.
5. Estimate scene scale from triangulated SMPL bone lengths.
6. Fit SMPL to metric 3D keypoints.
7. Refine and smooth the fitted SMPL sequence.
8. Convert back to Pi3 scale and update merged_result.

StudioRecon adds multi-person handling by using view_person_map to select the
correct per-view bounding box for each global human.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from tqdm import tqdm


@dataclass
class MultiViewSMPLFitterConfig:
    """Configuration for multi-view 3D-supervised SMPL fitting."""
    # Scale estimation settings
    scale_n_iters: int = 100
    scale_bone_loss_weight: float = 1.0
    scale_beta_prior_weight: float = 1.0
    scale_huber_delta: float = 0.5

    # SMPL fitting settings
    fit_n_iters: int = 30
    fit_beta_regularizer: float = 10.0
    fit_beta_regularizer2: float = 0.0

    # Temporal smoothing settings (reduce flickering)
    temporal_smoothing: bool = True
    pose_smooth_sigma: float = 1.0  # Gaussian sigma for pose (larger = smoother)
    trans_smooth_sigma: float = 1.0  # Gaussian sigma for translation


# SMPL 24 skeleton connectivity for bone length computation
SMPL24_SKELETON_CONNECTIVITY = [
    # Spine
    (0, 3),   # pelvis -> spine1
    (3, 6),   # spine1 -> spine2
    (6, 9),   # spine2 -> spine3
    (9, 12),  # spine3 -> neck
    (12, 15), # neck -> head
    # Left arm
    (12, 13), # neck -> left_collar
    (13, 16), # left_collar -> left_shoulder
    (16, 18), # left_shoulder -> left_elbow
    (18, 20), # left_elbow -> left_wrist
    # Right arm
    (12, 14), # neck -> right_collar
    (14, 17), # right_collar -> right_shoulder
    (17, 19), # right_shoulder -> right_elbow
    (19, 21), # right_elbow -> right_wrist
    # Left leg
    (0, 1),   # pelvis -> left_hip
    (1, 4),   # left_hip -> left_knee
    (4, 7),   # left_knee -> left_ankle
    # Right leg
    (0, 2),   # pelvis -> right_hip
    (2, 5),   # right_hip -> right_knee
    (5, 8),   # right_knee -> right_ankle
]


def extract_timestep(fname: str) -> str:
    """
    Extract timestep from frame name.
    Examples:
        'view_2_00001' -> '00001'
        'frame_0001' -> '0001'
    """
    parts = fname.split('_')
    return parts[-1]  # Last part is always timestep


class MultiViewSMPLFitter:
    """
    Multi-view 3D-supervised pipeline for SMPL acquisition with multi-person support.

    Uses StudioRecon's view_person_map for cross-view person association.

    Pipeline flow:
    1. Extract cross-view human mappings from view_person_map.
    2. Detect NLF keypoints per view and human.
    3. Triangulate world-space 3D keypoint supervision.
    4. Repair temporal keypoint outliers.
    5. Estimate Pi3-to-SMPL metric scale.
    6. Fit SMPL to metric 3D keypoints.
    7. Refine and smooth the fitted sequence.
    8. Convert back to Pi3 scale and update merged_result.
    """

    def __init__(
        self,
        nlf_wrapper,  # NLFModelWrapper from nlf_wrapper.py
        smpl_model: nn.Module,
        config: MultiViewSMPLFitterConfig = None,
        device: str = 'cuda',
    ):
        """
        Args:
            nlf_wrapper: NLFModelWrapper instance
            smpl_model: SMPL model for scale estimation
            config: Pipeline configuration
            device: Target device
        """
        self.nlf_wrapper = nlf_wrapper
        self.smpl_model = smpl_model
        self.config = config or MultiViewSMPLFitterConfig()
        self.device = device

        self.skeleton_connectivity = torch.tensor(
            SMPL24_SKELETON_CONNECTIVITY,
            dtype=torch.long,
            device=device
        )

    def run_pipeline(
        self,
        multiview_images: Dict[str, Dict[str, np.ndarray]],  # {view_name: {fname: img}}
        multiview_merged_results: Dict[str, dict],  # {view_name: per-view merged_result}
        multiview_cameras: Dict[str, Dict[str, dict]],  # {view_name: {fname: camdict}}
        merged_result: dict,  # Global merged_result with view_person_map
    ) -> dict:
        """
        Run the complete multi-view SMPL fitting with multi-person support.

        Args:
            multiview_images: Images per view per frame
            multiview_merged_results: Per-view merged results (for bbox lookup)
            multiview_cameras: Camera parameters per view per frame
            merged_result: Global merged_result with view_person_map

        Returns:
            Updated merged_result with NLF-fitted SMPL params
        """
        print("\n" + "="*70)
        print("[MULTI-VIEW SMPL FITTING] Multi-Person Multi-View SMPL Fitting")
        print("="*70)

        device = self.device

        print("\n[Human Tracks] Extracting cross-view mappings from view_person_map...")
        human_tracks = self._extract_human_tracks(merged_result, multiview_merged_results)

        if len(human_tracks) == 0:
            print("[ERROR] No humans found in merged_result!")
            return merged_result

        print("\n[NLF Keypoints] Detecting 2D keypoints per view...")
        kps_2d = self._detect_2d_keypoints(
            human_tracks, multiview_images, multiview_merged_results, multiview_cameras
        )

        print("\n[3D Supervision] Triangulating multi-view keypoints...")
        kps_3d, kps_3d_scores = self._triangulate_keypoints(kps_2d, multiview_cameras)

        if len(kps_3d) == 0:
            print("[ERROR] Triangulation failed for all humans!")
            return merged_result

        print("\n[Keypoint Consistency] Repairing temporal triangulation outliers...")
        kps_3d, kps_3d_scores = self._fix_keypoint_temporal_anomalies(kps_3d, kps_3d_scores)

        print("\n[Scale Estimation] Estimating Pi3-to-SMPL metric scale...")
        global_scale = self._estimate_global_scale(kps_3d, kps_3d_scores)

        print("\n[SMPL Fitting] Fitting SMPL to metric 3D keypoints...")
        smpl_results = self._fit_smpl(kps_3d, kps_3d_scores, global_scale)

        print("\n[Sequential Refinement] Reducing temporal discontinuities...")
        smpl_results = self._sequential_refine(smpl_results, kps_3d, kps_3d_scores, global_scale)

        if self.config.temporal_smoothing:
            print("\n[Temporal Smoothing] Smoothing fitted SMPL parameters...")
            smpl_results = self._apply_temporal_smoothing(
                smpl_results,
                pose_sigma=self.config.pose_smooth_sigma,
                trans_sigma=self.config.trans_smooth_sigma,
            )
        else:
            print("\n[Temporal Smoothing] Skipped because it is disabled in config.")

        # Update merged_result
        print("\n[MULTI-VIEW SMPL FITTING] Updating merged_result...")
        merged_result = self._update_merged_result(
            merged_result, smpl_results, global_scale, human_tracks
        )

        # Final summary comparison
        print("\n" + "="*70)
        print("[MULTI-VIEW SMPL FITTING] HUMAN COMPARISON SUMMARY")
        print("="*70)
        if hasattr(self, '_view_count_stats'):
            for human_id in sorted(self._view_count_stats.keys()):
                stats = self._view_count_stats[human_id]
                view_counts = [x[1] for x in stats]
                reproj_scores = [x[2] for x in stats]

                avg_views = sum(view_counts) / len(view_counts)
                min_views = min(view_counts)
                avg_reproj = sum(reproj_scores) / len(reproj_scores)

                # Flag potential issues
                issues = []
                if min_views < 3:
                    issues.append(f"ONLY {min_views} VIEWS")
                if avg_reproj < 0.1:
                    issues.append(f"LOW REPROJ {avg_reproj:.3f}")

                issue_str = f" [WARN] {', '.join(issues)}" if issues else " "
                print(f"  Human {human_id}: {len(stats)} frames, avg {avg_views:.1f} views, "
                      f"avg reproj {avg_reproj:.3f}{issue_str}")

            # Clean up stats for next run
            self._view_count_stats = {}

        print("\n[MULTI-VIEW SMPL FITTING] Complete!")
        print("="*70 + "\n")
        return merged_result

    def _extract_human_tracks(
        self,
        merged_result: dict,
        multiview_merged_results: Dict[str, dict],
    ) -> Dict[int, dict]:
        """
        Extract human data including view_person_map for cross-view association.

        Returns:
            human_tracks: {
                human_id: {
                    'frames': {
                        fname: {  # reference frame name (e.g., 'view_2_00001')
                            'timestep': '00001',
                            'view_person_map': {view_name: person_id},
                        }
                    }
                }
            }
        """
        human_tracks = {}

        for shot_id in merged_result:
            for human_id in merged_result[shot_id]:
                if human_id == 'view_person_map':  # Skip metadata keys
                    continue

                human_frames = merged_result[shot_id][human_id]

                if human_id not in human_tracks:
                    human_tracks[human_id] = {'frames': {}, 'shot_id': shot_id}

                for fname, frame_data in human_frames.items():
                    view_person_map = frame_data.get('view_person_map', {})
                    timestep = extract_timestep(fname)

                    human_tracks[human_id]['frames'][fname] = {
                        'timestep': timestep,
                        'view_person_map': view_person_map,
                    }

        # Print detailed statistics per human
        print("\n  === HUMAN DATA EXTRACTION ===")
        for human_id, data in human_tracks.items():
            n_frames = len(data['frames'])
            if n_frames == 0:
                print(f"  Human {human_id}: NO FRAMES!")
                continue

            # Analyze view coverage across all frames
            all_view_person_maps = [f['view_person_map'] for f in data['frames'].values()]

            # Count views per frame
            view_counts = [len(vpm) for vpm in all_view_person_maps]
            min_views = min(view_counts)
            max_views = max(view_counts)
            avg_views = sum(view_counts) / len(view_counts)

            # Collect all unique views and their person_ids
            view_to_person_ids = {}
            for vpm in all_view_person_maps:
                for view_name, person_id in vpm.items():
                    if view_name not in view_to_person_ids:
                        view_to_person_ids[view_name] = set()
                    view_to_person_ids[view_name].add(person_id)

            print(f"  Human {human_id}: {n_frames} frames, views/frame=[min={min_views}, max={max_views}, avg={avg_views:.1f}]")
            for view_name in sorted(view_to_person_ids.keys()):
                person_ids = sorted(view_to_person_ids[view_name])
                print(f"    {view_name}: person_ids={person_ids}")

            # CRITICAL: Check for frames with fewer views than expected
            if min_views < max_views:
                low_view_frames = [fname for fname, f in data['frames'].items()
                                   if len(f['view_person_map']) == min_views]
                print(f"    [WARNING] {len(low_view_frames)} frames have only {min_views} views!")
                if len(low_view_frames) <= 5:
                    for fname in low_view_frames[:5]:
                        print(f"      - {fname}: {data['frames'][fname]['view_person_map']}")

        return human_tracks

    def _detect_2d_keypoints(
        self,
        human_tracks: Dict[int, dict],
        multiview_images: Dict[str, Dict[str, np.ndarray]],
        multiview_merged_results: Dict[str, dict],
        multiview_cameras: Dict[str, Dict[str, dict]],
    ) -> Dict[int, Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        Detect 2D keypoints using NLF for each human in each view.

        Uses view_person_map to find correct bbox for each human in each view.

        Returns:
            kps_2d: {human_id: {timestep: {view_name: (joints2d (24,2), scores (24,))}}}
        """
        device = self.device
        kps_2d = {}

        for human_id, data in tqdm(human_tracks.items(), desc="Processing humans"):
            kps_2d[human_id] = {}

            for ref_fname, frame_info in data['frames'].items():
                timestep = frame_info['timestep']
                view_person_map = frame_info['view_person_map']

                if timestep not in kps_2d[human_id]:
                    kps_2d[human_id][timestep] = {}

                # Process each view where this human is visible
                # First, collect bboxes and check consistency
                view_bboxes = {}
                view_camdicts = {}
                skip_reasons = {}  # Track why views are skipped

                for view_name, person_id in view_person_map.items():
                    if view_name not in multiview_images:
                        skip_reasons[view_name] = f"view not in images"
                        continue

                    # Construct view-specific frame name
                    view_fname = f"{view_name}_{timestep}"

                    # Get image
                    if view_fname not in multiview_images[view_name]:
                        skip_reasons[view_name] = f"fname {view_fname} not in images"
                        continue

                    # Get camera
                    if view_name not in multiview_cameras:
                        skip_reasons[view_name] = f"view not in cameras"
                        continue
                    if view_fname not in multiview_cameras[view_name]:
                        skip_reasons[view_name] = f"fname {view_fname} not in cameras"
                        continue
                    camdict = multiview_cameras[view_name][view_fname]

                    # Get bbox from per-view merged_result using person_id
                    bbox = self._get_bbox_for_person(
                        multiview_merged_results, view_name, view_fname, person_id
                    )
                    if bbox is None:
                        skip_reasons[view_name] = f"no bbox for person_id={person_id}"
                        continue

                    view_bboxes[view_name] = bbox
                    view_camdicts[view_name] = camdict

                # Log if views were skipped (first frame only for each human)
                if skip_reasons and timestep == sorted(data['frames'].values(), key=lambda x: x['timestep'])[0]['timestep']:
                    print(f"    [DEBUG] Human {human_id} frame {timestep}: skipped views:")
                    for vn, reason in skip_reasons.items():
                        print(f"      {vn}: {reason}")

                # Now process views with valid bboxes
                nlf_failures = []
                for view_name, bbox in view_bboxes.items():
                    view_fname = f"{view_name}_{timestep}"
                    img = multiview_images[view_name][view_fname]
                    camdict = view_camdicts[view_name]

                    # Run NLF inference
                    try:
                        joints2d, scores = self._run_nlf_2d(img, bbox, camdict)
                        if joints2d is not None:
                            kps_2d[human_id][timestep][view_name] = (joints2d, scores)
                        else:
                            nlf_failures.append(f"{view_name}: NLF returned None")
                    except Exception as e:
                        nlf_failures.append(f"{view_name}: {type(e).__name__}")
                        continue

                # Log NLF failures for first few frames
                if nlf_failures and len(kps_2d[human_id]) <= 3:
                    print(f"    [DEBUG] Human {human_id} frame {timestep}: NLF failures: {nlf_failures}")

        # Print statistics per human
        total_detections = 0
        for human_id, timesteps in kps_2d.items():
            human_detections = sum(len(views) for views in timesteps.values())
            total_detections += human_detections

            # Analyze view coverage consistency
            view_counts = [len(views) for views in timesteps.values()]
            if len(view_counts) > 0:
                min_views = min(view_counts)
                max_views = max(view_counts)
                avg_views = sum(view_counts) / len(view_counts)

                # Get actual view names used
                all_views_used = set()
                for views in timesteps.values():
                    all_views_used.update(views.keys())

                print(f"  Human {human_id}: {len(timesteps)} frames, "
                      f"views={sorted(all_views_used)}, "
                      f"view_count=[min={min_views}, max={max_views}, avg={avg_views:.1f}]")

                # Warn if inconsistent view coverage
                if min_views != max_views:
                    print(f"    [WARNING] Inconsistent view coverage! Some frames have fewer views.")

        print(f"  Total 2D detections: {total_detections}")

        return kps_2d

    def _get_bbox_for_person(
        self,
        multiview_merged_results: Dict[str, dict],
        view_name: str,
        view_fname: str,
        person_id: int,
        debug: bool = False,
    ) -> Optional[torch.Tensor]:
        """
        Get bounding box for a specific person from per-view merged_result.

        Args:
            multiview_merged_results: {view_name: {shot_id: {person_id: {fname: data}}}}
            view_name: View name (e.g., 'view_0')
            view_fname: Frame name in this view (e.g., 'view_0_00001')
            person_id: Per-view person ID
            debug: Print debug info

        Returns:
            bbox: (4,) tensor [x, y, w, h] or (5,) [x, y, w, h, score]
        """
        if view_name not in multiview_merged_results:
            if debug:
                print(f"      [_get_bbox] {view_name} not in multiview_merged_results")
            return None

        view_merged = multiview_merged_results[view_name]

        for shot_id in view_merged:
            if debug:
                available_persons = list(view_merged[shot_id].keys())
                print(f"      [_get_bbox] {view_name} shot {shot_id}: persons={available_persons}, looking for {person_id}")

            if person_id not in view_merged[shot_id]:
                continue

            person_data = view_merged[shot_id][person_id]
            if view_fname not in person_data:
                if debug:
                    available_frames = list(person_data.keys())[:5]
                    print(f"      [_get_bbox] {view_fname} not in person_data, available: {available_frames}...")
                continue

            frame_data = person_data[view_fname]
            bbox = frame_data.get('bbox', None)
            if bbox is not None:
                if isinstance(bbox, np.ndarray):
                    return torch.from_numpy(bbox).float()
                return bbox.float()

        if debug:
            print(f"      [_get_bbox] No bbox found for {view_name}/{view_fname}/person_{person_id}")
        return None

    def _run_nlf_2d(
        self,
        img: np.ndarray,
        bbox: torch.Tensor,
        camdict: dict,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Run NLF to get 2D keypoints (joints + vertices) for a single person.

        CRITICAL: Returns BOTH joints (24) AND vertices (1024) = 1048 total points.
        This follows the NLF multi-view path: more 2D constraints make the
        downstream SMPL fit better conditioned.

        Args:
            img: (H, W, 3) BGR image
            bbox: (4,) [x, y, w, h] or (5,) [x, y, w, h, score]
            camdict: Camera dictionary with 'intrinsic'

        Returns:
            keypoints2d: (N, 2) 2D keypoints (24 joints + up to 1024 vertices) or None
            scores: (N,) confidence scores or None
        """
        device = self.device

        # Prepare image tensor (RGB, normalized)
        img_rgb = img[:, :, ::-1].copy()  # BGR to RGB
        img_tensor = torch.from_numpy(img_rgb).to(device)
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0).float() / 255.0

        # Prepare intrinsic matrix
        K = torch.tensor(
            camdict['intrinsic'][:3, :3],
            device=device,
            dtype=torch.float32
        ).unsqueeze(0)

        # NLF expects boxes as [x, y, w, h, score]. CoMotion stores [x, y, w, h].
        bbox_tensor = bbox.to(device).float().reshape(-1)
        if bbox_tensor.numel() == 4:
            bbox_tensor = torch.cat([bbox_tensor, torch.ones(1, device=device)])
        elif bbox_tensor.numel() != 5:
            raise ValueError(f"Expected bbox with 4 or 5 values, got shape {tuple(bbox.shape)}")
        bbox_tensor = bbox_tensor.reshape(1, 5)
        boxes = [bbox_tensor]

        # Run NLF inference - returns BOTH joints AND vertices
        result = self.nlf_wrapper.infer_smpl_keypoints(
            images=img_tensor,
            boxes=boxes,
            intrinsic_matrix=K,
            extrinsic_matrix=None,
            model_name="smpl",
        )

        # Extract FULL 2D keypoints (joints + vertices)
        joints2d_list = result.get('joints2d', [])
        vertices2d_list = result.get('vertices2d', [])
        joints_conf_list = result.get('joints_confidences', [])
        vertices_conf_list = result.get('vertices_confidences', [])

        if len(joints2d_list) > 0 and len(joints2d_list[0]) > 0:
            joints2d = joints2d_list[0][0]  # (24, 2)

            # Get vertices if available
            vertices2d = None
            if vertices2d_list and len(vertices2d_list) > 0 and len(vertices2d_list[0]) > 0:
                vertices2d = vertices2d_list[0][0]  # (1024, 2)

            # Get confidences
            joints_conf = (
                joints_conf_list[0][0]
                if len(joints_conf_list) > 0 and len(joints_conf_list[0]) > 0
                else torch.ones(joints2d.shape[0], device=device)
            )

            # Concatenate: joints first, then vertices (matching NLF format for fit_smpl_model)
            # Always return the full NLF SMPL target layout: 24 joints + 1024 vertices.
            if vertices2d is not None and vertices2d.numel() > 0:
                vertices_conf = (
                    vertices_conf_list[0][0]
                    if vertices_conf_list and len(vertices_conf_list) > 0 and len(vertices_conf_list[0]) > 0
                    else torch.ones(vertices2d.shape[0], device=device) * 0.5  # Lower weight for vertices
                )
                keypoints2d = torch.cat([joints2d, vertices2d], dim=0)  # (24+1024, 2)
                scores = torch.cat([joints_conf, vertices_conf], dim=0)  # (1048,)
            else:
                # Pad with zeros to keep the NLF SMPL target layout stable.
                # Zero confidence ensures these padded vertices don't affect optimization
                num_vertices = 1024  # SMPL has 6890 vertices, but NLF uses 1024 sampled
                vertices2d_padded = torch.zeros(num_vertices, 2, device=device)
                vertices_conf_padded = torch.zeros(num_vertices, device=device)
                keypoints2d = torch.cat([joints2d, vertices2d_padded], dim=0)  # (1048, 2)
                scores = torch.cat([joints_conf, vertices_conf_padded], dim=0)  # (1048,)

            return keypoints2d.cpu(), scores.cpu()

        return None, None

    def _triangulate_keypoints(
        self,
        kps_2d: Dict[int, Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]],
        multiview_cameras: Dict[str, Dict[str, dict]],
    ) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[int, Dict[str, torch.Tensor]]]:
        """
        Triangulate 2D keypoints from multiple views to get world-space 3D keypoints.

        Uses weighted pairwise DLT from Hartley/Zisserman.

        IMPORTANT: Triangulates ALL keypoints (24 joints + 1024 vertices = 1048 total).
        This is critical for stable SMPL fitting.

        Args:
            kps_2d: {human_id: {timestep: {view_name: (keypoints2d (N,2), scores (N,))}}}
            multiview_cameras: {view_name: {fname: camdict}}

        Returns:
            kps_3d: {human_id: {timestep: (N, 3)}} - N is typically 1048 (24 joints + 1024 vertices)
            kps_3d_scores: {human_id: {timestep: (N,)}}
        """
        device = self.device

        kps_3d = {}
        kps_3d_scores = {}

        for human_id in kps_2d:
            kps_3d[human_id] = {}
            kps_3d_scores[human_id] = {}

            timesteps = sorted(kps_2d[human_id].keys())
            n_triangulated = 0

            for timestep in timesteps:
                view_data = kps_2d[human_id][timestep]

                # Need at least 2 views
                if len(view_data) < 2:
                    continue

                # Collect keypoints, projection matrices, and intrinsics
                kps_list = []
                scores_list = []
                P_list = []
                K_list = []  # For normalized reprojection error

                for view_name, (joints2d, scores) in sorted(view_data.items()):
                    # Construct frame name for camera lookup
                    view_fname = f"{view_name}_{timestep}"

                    # Get camera
                    if view_name not in multiview_cameras:
                        continue
                    if view_fname not in multiview_cameras[view_name]:
                        continue

                    camdict = multiview_cameras[view_name][view_fname]
                    K = torch.tensor(
                        camdict['intrinsic'][:3, :3],
                        device=device,
                        dtype=torch.float32
                    )
                    w2c = torch.tensor(
                        camdict['w2c'][:3, :4],
                        device=device,
                        dtype=torch.float32
                    )
                    P = K @ w2c

                    kps_list.append(joints2d.to(device))
                    scores_list.append(scores.to(device))
                    P_list.append(P)
                    K_list.append(K)  # Store intrinsics for reprojection scoring

                if len(kps_list) < 2:
                    continue

                # Check keypoint shape consistency across views
                kps_shapes = [kps.shape[0] for kps in kps_list]
                if len(set(kps_shapes)) > 1:
                    # Inconsistent shapes - truncate to minimum
                    min_kps = min(kps_shapes)
                    print(f"    [WARNING] Human {human_id} frame {timestep}: inconsistent keypoint counts {kps_shapes}, truncating to {min_kps}")
                    kps_list = [kps[:min_kps] for kps in kps_list]
                    scores_list = [s[:min_kps] for s in scores_list]

                # Stack for triangulation
                kps_stack = torch.stack(kps_list, dim=0)  # (V, N, 2)
                scores_stack = torch.stack(scores_list, dim=0)  # (V, N)
                P_stack = torch.stack(P_list, dim=0)  # (V, 3, 4)
                K_stack = torch.stack(K_list, dim=0)  # (V, 3, 3)

                # Triangulate each keypoint using weighted pairwise DLT.
                kps_3d_frame = self._triangulate_dlt(P_stack, kps_stack, scores_stack)

                # CRITICAL: Compute reprojection error to filter bad triangulations
                # using the same normalized pairwise reprojection consensus score
                # as the 3D-supervised SMPL fitting path.
                reproj_score = self._compute_reprojection_score(
                    kps_3d_frame, kps_stack, P_stack, scores_stack,
                    Ks=K_stack,  # Pass intrinsics for normalized error
                    lambda_exp_decay=1.0  #  default
                )

                # Final confidence: use only the reprojection consensus score.
                n_views = len(kps_list)  # Keep for diagnostics
                kps_3d_score = reproj_score

                # QUALITY CHECK 1: Validate 3D points are finite and reasonable
                if not torch.isfinite(kps_3d_frame).all():
                    n_invalid = (~torch.isfinite(kps_3d_frame)).sum().item()
                    print(f"    [SKIP] Human {human_id} frame {timestep}: {n_invalid} non-finite 3D points")
                    continue

                # Check for extreme values (likely bad triangulation)
                max_coord = kps_3d_frame.abs().max().item()
                if max_coord > 1000:  # Unreasonably large
                    print(f"    [SKIP] Human {human_id} frame {timestep}: extreme coords (max={max_coord:.1f})")
                    continue

                # QUALITY CHECK 2: Skip frames with very low overall reprojection quality
                # This prevents bad triangulations from contaminating SMPL fitting
                mean_reproj_score = reproj_score[:24].mean().item()  # Only check joints, not vertices
                min_reproj_threshold = 0.01  # Very lenient - just catch catastrophic failures

                if mean_reproj_score < min_reproj_threshold:
                    print(f"    [SKIP] Human {human_id} frame {timestep}: reproj_score={mean_reproj_score:.4f} < {min_reproj_threshold}")
                    continue

                kps_3d[human_id][timestep] = kps_3d_frame.cpu()
                kps_3d_scores[human_id][timestep] = kps_3d_score.cpu()
                n_triangulated += 1

                # Track per-view count for diagnostics
                if not hasattr(self, '_view_count_stats'):
                    self._view_count_stats = {}
                if human_id not in self._view_count_stats:
                    self._view_count_stats[human_id] = []
                self._view_count_stats[human_id].append((timestep, n_views, mean_reproj_score))

            # Diagnostic: print detailed stats per human
            if n_triangulated > 0:
                all_scores = [kps_3d_scores[human_id][t].mean().item()
                              for t in kps_3d_scores[human_id]]
                mean_score = sum(all_scores) / len(all_scores)
                min_score = min(all_scores)
                max_score = max(all_scores)

                # Analyze view count distribution from tracked stats
                if hasattr(self, '_view_count_stats') and human_id in self._view_count_stats:
                    view_counts = [x[1] for x in self._view_count_stats[human_id]]
                    reproj_scores = [x[2] for x in self._view_count_stats[human_id]]
                    min_views = min(view_counts)
                    max_views = max(view_counts)
                    avg_views = sum(view_counts) / len(view_counts)
                    avg_reproj = sum(reproj_scores) / len(reproj_scores)

                    print(f"  Human {human_id}: {n_triangulated} frames triangulated")
                    print(f"    Views/frame: min={min_views}, max={max_views}, avg={avg_views:.1f}")
                    print(f"    Reproj score: min={min_score:.4f}, max={max_score:.4f}, avg={avg_reproj:.4f}")

                    # CRITICAL: Flag humans with consistently fewer views
                    if max_views < 4:
                        print(f"    [WARNING] Human {human_id} has max {max_views} views - may have poor triangulation!")
                else:
                    print(f"  Human {human_id}: {n_triangulated} frames, mean reproj score: {mean_score:.4f}")
            else:
                print(f"  Human {human_id}: {n_triangulated} frames triangulated [NO DATA]")

        return kps_3d, kps_3d_scores

    def _triangulate_dlt(
        self,
        Ps: torch.Tensor,     # (V, 3, 4) projection matrices
        points: torch.Tensor, # (V, N, 2) 2D points per view
        weights: torch.Tensor, # (V, N) weights per view
    ) -> torch.Tensor:
        """
        Triangulate using weighted pairwise DLT.

        - For V views, creates (V choose 2) pairs
        - Each pair contributes 4 rows to the linear system
        - Uses sqrt(w_i * w_j) weighting per pair
        - More robust than direct DLT when some views have poor geometry

        Reference: Hartley/Zisserman 12.2 pag.312

        Returns:
            points_3d: (N, 3) 3D points in world coordinates
        """
        import itertools

        V, N, _ = points.shape
        device = points.device
        dtype = points.dtype

        # Create all view pairs.
        pairs = list(itertools.combinations(range(V), 2))
        n_pairs = len(pairs)

        if n_pairs == 0:
            return torch.zeros(N, 3, device=device, dtype=dtype)

        # Build the linear system for ALL points at once (vectorized)
        # X shape: (N, n_pairs, 4, 4) - 4 equations per pair
        X = torch.zeros(N, n_pairs, 4, 4, device=device, dtype=dtype)

        for pair_idx, (view_i, view_j) in enumerate(pairs):
            # Get points and projection matrices for this pair
            points_i = points[view_i]  # (N, 2)
            points_j = points[view_j]  # (N, 2)
            P_i = Ps[view_i]  # (3, 4)
            P_j = Ps[view_j]  # (3, 4)

            # Pair weight: sqrt(w_i * w_j).
            pair_weights = torch.sqrt(weights[view_i] * weights[view_j])  # (N,)

            # Build 4 equations for this pair (2 from each view)
            # Equation from view i: x * P[2,:] - P[0,:] = 0, y * P[2,:] - P[1,:] = 0
            # Equation from view j: x * P[2,:] - P[0,:] = 0, y * P[2,:] - P[1,:] = 0

            u_i, v_i = points_i[:, 0], points_i[:, 1]  # (N,)
            u_j, v_j = points_j[:, 0], points_j[:, 1]  # (N,)

            # Row 0: u_i * P_i[2] - P_i[0]
            X[:, pair_idx, 0, :] = pair_weights.unsqueeze(-1) * (
                u_i.unsqueeze(-1) * P_i[2:3, :] - P_i[0:1, :]
            )
            # Row 1: v_i * P_i[2] - P_i[1]
            X[:, pair_idx, 1, :] = pair_weights.unsqueeze(-1) * (
                v_i.unsqueeze(-1) * P_i[2:3, :] - P_i[1:2, :]
            )
            # Row 2: u_j * P_j[2] - P_j[0]
            X[:, pair_idx, 2, :] = pair_weights.unsqueeze(-1) * (
                u_j.unsqueeze(-1) * P_j[2:3, :] - P_j[0:1, :]
            )
            # Row 3: v_j * P_j[2] - P_j[1]
            X[:, pair_idx, 3, :] = pair_weights.unsqueeze(-1) * (
                v_j.unsqueeze(-1) * P_j[2:3, :] - P_j[1:2, :]
            )

        # Reshape: (N, n_pairs * 4, 4) for batched SVD
        X = X.reshape(N, n_pairs * 4, 4)

        # Solve using batched SVD
        try:
            _, _, Vh = torch.linalg.svd(X)
            # Last row of V^T (or last column of V) is the solution
            points_3d_h = Vh[:, -1, :]  # (N, 4) homogeneous

            # Convert from homogeneous
            w = points_3d_h[:, 3:4]  # (N, 1)
            valid_mask = w.abs() > 1e-8
            points_3d = torch.where(
                valid_mask,
                points_3d_h[:, :3] / w,
                torch.zeros_like(points_3d_h[:, :3])
            )
        except Exception as e:
            print(f"    [WARNING] SVD failed in triangulation: {e}")
            points_3d = torch.zeros(N, 3, device=device, dtype=dtype)

        return points_3d

    def _compute_reprojection_score(
        self,
        kps_3d: torch.Tensor,       # (N, 3) triangulated 3D points
        kps_2d: torch.Tensor,       # (V, N, 2) original 2D points
        P_matrices: torch.Tensor,   # (V, 3, 4) projection matrices
        kps_2d_scores: torch.Tensor, # (V, N) 2D confidence scores
        Ks: torch.Tensor,           # (V, 3, 3) intrinsic matrices
        lambda_exp_decay: float = 1.0,  #  default
    ) -> torch.Tensor:
        """
        Compute reprojection-based confidence score for triangulated points.

        1. Normalized reprojection error (pixels / focal_length)
        2. Per-pair score: sqrt(exp(-lambda * e_i) * exp(-lambda * e_j))
        3. Weighted mean of (scores * pair_weights) across all pairs

        Args:
            kps_3d: Triangulated 3D points (N, 3)
            kps_2d: Original 2D detections (V, N, 2)
            P_matrices: Projection matrices (V, 3, 4)
            kps_2d_scores: 2D detection confidences (V, N)
            Ks: Intrinsic matrices (V, 3, 3) for focal length normalization
            lambda_exp_decay: Exponential decay factor (default: 1.0)

        Returns:
            scores: (N,) reprojection-based confidence scores in [0, 1]
        """
        device = kps_3d.device
        V, N, _ = kps_2d.shape

        # Project 3D points back to each view
        kps_3d_homo = torch.cat([
            kps_3d,
            torch.ones(N, 1, device=device)
        ], dim=-1)  # (N, 4)

        # Compute NORMALIZED reprojection errors for each view
        reproj_errors_normalized = []
        for v in range(V):
            P = P_matrices[v]  # (3, 4)

            # Project: P @ X_homo -> (3,) then divide by z
            proj = torch.einsum('ij,nj->ni', P, kps_3d_homo)  # (N, 3)
            proj_2d = proj[:, :2] / (proj[:, 2:3] + 1e-8)  # (N, 2)

            # Reprojection error (pixel distance)
            error_pixels = torch.norm(proj_2d - kps_2d[v], dim=-1)  # (N,)

            # Normalize by focal length, matching the NLF/Kineo reprojection score.
            # f = (fx + fy) / 2
            fx, fy = Ks[v, 0, 0], Ks[v, 1, 1]
            f = (fx + fy) / 2
            error_normalized = error_pixels / (f + 1e-8)

            reproj_errors_normalized.append(error_normalized)

        reproj_errors_normalized = torch.stack(reproj_errors_normalized, dim=0)  # (V, N)

        # Pairwise consensus score.
        # For each pair of views:
        #   pair_score = sqrt(exp(-lambda * e_view_i) * exp(-lambda * e_view_j))
        #              = sqrt(exp(-lambda * (e_i + e_j)))
        #              = exp(-lambda * (e_i + e_j) / 2)
        if V >= 2:
            scores_list = []
            weights_list = []

            for i in range(V - 1):
                for j in range(i + 1, V):
                    # Errors for this view pair: (2, N)
                    e_pair = reproj_errors_normalized[[i, j], :]

                    # sqrt(exp(-lambda * e_i) * exp(-lambda * e_j)).
                    pair_score = torch.sqrt(
                        torch.exp(-lambda_exp_decay * e_pair).prod(dim=0)
                    )  # (N,)

                    # Pair weight: sqrt(w_i * w_j)
                    pair_weight = torch.sqrt(kps_2d_scores[i] * kps_2d_scores[j])  # (N,)

                    scores_list.append(pair_score)
                    weights_list.append(pair_weight)

            # Stack: (N, n_pairs)
            scores = torch.stack(scores_list, dim=-1)
            weights = torch.stack(weights_list, dim=-1)

            # Mean weighted score across all view pairs.
            total_score = (scores * weights).mean(dim=-1)  # (N,)
        else:
            # Single view - fallback
            e = reproj_errors_normalized[0]
            total_score = torch.exp(-lambda_exp_decay * e) * kps_2d_scores[0]

        return torch.clamp(total_score, 0.0, 1.0)

    def _estimate_global_scale(
        self,
        kps_3d: Dict[int, Dict[str, torch.Tensor]],
        kps_3d_scores: Dict[int, Dict[str, torch.Tensor]],
    ) -> float:
        """
        Estimate global scale from triangulated 3D keypoints.

        global_scale = SMPL_bone / triangulated_bone

        This converts from arbitrary COLMAP scale to metric.
        After applying this scale to triangulated points, they're in meters.

        NOTE: Uses only the first 24 joints for bone length computation,
        not the additional 1024 vertices.

        Returns:
            global_scale: Scale factor (triangulated -> metric)
        """
        device = self.device
        cfg = self.config

        NUM_JOINTS = 24  # Only use joints for bone length computation

        subject_bone_lengths = []
        subject_bone_scores = []
        human_mean_bones = {}

        print("  Per-human bone length analysis:")
        for human_id in sorted(kps_3d.keys(), key=str):
            frame_bone_lengths = []
            frame_bone_scores = []

            for timestep, keypoints in kps_3d[human_id].items():
                scores = kps_3d_scores[human_id][timestep]

                joints = keypoints[:NUM_JOINTS].to(device)
                joint_scores = scores[:NUM_JOINTS].to(device)

                frame_bone_lengths.append(
                    self._compute_bone_lengths(joints.unsqueeze(0)).squeeze(0)
                )
                frame_bone_scores.append(
                    self._compute_bone_scores(joint_scores.unsqueeze(0)).squeeze(0)
                )

            if not frame_bone_lengths:
                continue

            bone_lengths = torch.stack(frame_bone_lengths, dim=0)  # (F, B)
            bone_scores = torch.stack(frame_bone_scores, dim=0)  # (F, B)
            bone_lengths = torch.nan_to_num(bone_lengths, nan=0.0, posinf=0.0, neginf=0.0)
            bone_scores = torch.nan_to_num(bone_scores, nan=0.0, posinf=0.0, neginf=0.0)

            median_bone_lengths = self._weighted_median(bone_lengths, bone_scores)
            mean_bone_scores = bone_scores.mean(dim=0)

            valid = mean_bone_scores > 0
            if valid.any():
                avg_bone = (
                    median_bone_lengths[valid] * mean_bone_scores[valid]
                ).sum() / (mean_bone_scores[valid].sum() + 1e-8)
            else:
                avg_bone = median_bone_lengths.mean()

            subject_bone_lengths.append(median_bone_lengths)
            subject_bone_scores.append(mean_bone_scores)
            human_mean_bones[human_id] = avg_bone.item()
            print(f"    Human {human_id}: avg bone length = {avg_bone.item():.4f}")

        if len(human_mean_bones) > 1:
            bone_values = list(human_mean_bones.values())
            ratio = max(bone_values) / (min(bone_values) + 1e-8)
            if ratio > 1.5:
                print(f"  [WARNING] Large bone length ratio between humans: {ratio:.2f}x")
                print(f"    This may indicate different scales or poor triangulation for some humans!")

        if len(subject_bone_lengths) == 0:
            print("  [WARNING] No triangulated keypoints for scale estimation!")
            return 1.0

        bone_lengths_by_subject = torch.stack(subject_bone_lengths, dim=0)  # (H, B)
        bone_scores_by_subject = torch.stack(subject_bone_scores, dim=0)  # (H, B)
        n_subjects = bone_lengths_by_subject.shape[0]

        flat_bone_lengths = bone_lengths_by_subject.reshape(-1)
        flat_bone_scores = bone_scores_by_subject.reshape(-1)

        # Get SMPL bone lengths (metric, ~meters)
        smpl_joints = self._get_smpl_joints(torch.zeros(n_subjects, 10, device=device))
        smpl_bone_lengths = self._compute_bone_lengths(smpl_joints)  # (H, B)
        flat_smpl_bone_lengths = smpl_bone_lengths.reshape(-1)

        # Initial scale estimate from best bone
        # global_scale = smpl_bone / triangulated_bone
        best_bone_idx = flat_bone_scores.argmax()
        init_scale = flat_smpl_bone_lengths[best_bone_idx] / (flat_bone_lengths[best_bone_idx] + 1e-8)

        if not torch.isfinite(init_scale) or init_scale <= 0:
            print(f"  [WARNING] Invalid initial scale: {init_scale}, using 1.0")
            init_scale = torch.tensor(1.0, device=device)

        print(f"  Initial scale estimate: {init_scale.item():.4f}")
        print(f"    (Triangulated bone ~{flat_bone_lengths[best_bone_idx].item():.4f}, SMPL bone ~{flat_smpl_bone_lengths[best_bone_idx].item():.4f})")

        # Optimize one global scale and subject-specific SMPL shapes jointly.
        log_scale = torch.log(init_scale).clone().requires_grad_(True)
        betas = torch.zeros(n_subjects, 10, device=device, requires_grad=True)

        optimizer = torch.optim.LBFGS(
            [log_scale, betas],
            lr=1.0,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()

            current_scale = log_scale.exp()

            # Scaled triangulated bone lengths (should match metric SMPL bones)
            scaled_triangulated_bones = current_scale * flat_bone_lengths

            # SMPL bone lengths with one shape vector per subject
            smpl_joints = self._get_smpl_joints(betas)
            smpl_bone_lengths = self._compute_bone_lengths(smpl_joints).reshape(-1)

            # Bone length loss (Huber)
            valid_mask = (
                (scaled_triangulated_bones > 0)
                & (flat_bone_scores > 0)
                & torch.isfinite(scaled_triangulated_bones)
                & torch.isfinite(smpl_bone_lengths)
            )
            if valid_mask.sum() == 0:
                return torch.tensor(0.0, device=device, requires_grad=True)

            bone_loss = torch.nn.functional.huber_loss(
                smpl_bone_lengths[valid_mask],
                scaled_triangulated_bones[valid_mask],
                delta=cfg.scale_huber_delta,
                reduction='none',
            )

            weights = flat_bone_scores[valid_mask]
            bone_loss = (bone_loss * weights).sum() / (weights.sum() + 1e-8)

            beta_loss = (betas ** 2).sum(dim=-1).mean()

            total_loss = cfg.scale_bone_loss_weight * bone_loss + cfg.scale_beta_prior_weight * beta_loss
            total_loss.backward()
            return total_loss

        # Optimization loop
        prev_losses = []
        for i in tqdm(range(cfg.scale_n_iters), desc="Scale estimation", leave=False):
            loss = optimizer.step(closure)

            if len(prev_losses) >= 5:
                if all(abs(l - loss.item()) < 1e-9 for l in prev_losses[-5:]):
                    break
            prev_losses.append(loss.item())

        final_scale = log_scale.exp().detach().item()
        print(f"  Final global_scale: {final_scale:.4f}")
        print(f"    Triangulated x {final_scale:.4f} = Metric (meters)")
        print(f"    PI3 SMPL scale = 1/{final_scale:.4f} = {1/final_scale:.4f}")

        return final_scale

    def _fit_smpl(
        self,
        kps_3d: Dict[int, Dict[str, torch.Tensor]],
        kps_3d_scores: Dict[int, Dict[str, torch.Tensor]],
        global_scale: float,
    ) -> Dict[int, Dict[str, dict]]:
        """
        Fit SMPL to triangulated 3D keypoints (scaled to metric).

        IMPORTANT: Uses full keypoints (24 joints + 1024 vertices = 1048 total).
        This provides much more constraint for stable SMPL fitting.

        Returns:
            smpl_results: {human_id: {timestep: {'pose': (72,), 'trans': (3,), 'betas': (10,)}}}
        """
        device = self.device
        cfg = self.config

        # Expected number of keypoints from NLF
        NUM_JOINTS = 24
        NUM_VERTICES = 1024
        EXPECTED_TOTAL = NUM_JOINTS + NUM_VERTICES

        smpl_results = {}

        for human_id in kps_3d:
            smpl_results[human_id] = {}

            timesteps = sorted(kps_3d[human_id].keys())
            if len(timesteps) == 0:
                continue

            # Check keypoint count consistency across frames
            kps_shapes = [kps_3d[human_id][t].shape[0] for t in timesteps]
            if len(set(kps_shapes)) > 1:
                print(f"  [WARNING] Human {human_id}: inconsistent keypoint counts across frames: {set(kps_shapes)}")
                # Use minimum to be safe
                n_keypoints = min(kps_shapes)
                print(f"    Truncating all frames to {n_keypoints} keypoints")
            else:
                n_keypoints = kps_shapes[0]

            print(f"  Fitting SMPL for Human {human_id} ({len(timesteps)} frames, {n_keypoints} keypoints/frame)...")

            # Stack keypoints for batch fitting, truncating to consistent size
            kps_stack = torch.stack(
                [kps_3d[human_id][t][:n_keypoints].to(device) for t in timesteps],
                dim=0
            )  # (F, N, 3)
            scores_stack = torch.stack(
                [kps_3d_scores[human_id][t][:n_keypoints].to(device) for t in timesteps],
                dim=0
            )  # (F, N)

            # Scale keypoints to metric
            kps_metric = kps_stack * global_scale

            # NLF's SMPL fitter expects (joints + vertices) = 1048 total
            # If we have fewer keypoints (only joints), pad with zeros
            if n_keypoints < EXPECTED_TOTAL:
                # Pad with zeros to reach expected size
                pad_size = EXPECTED_TOTAL - n_keypoints
                kps_metric = torch.cat([
                    kps_metric,
                    torch.zeros(len(timesteps), pad_size, 3, device=device),
                ], dim=1)
                scores_stack = torch.cat([
                    scores_stack,
                    torch.zeros(len(timesteps), pad_size, device=device),
                ], dim=1)
                print(f"    [INFO] Padded {pad_size} zero vertices (only had {n_keypoints} keypoints)")

            # Run NLF SMPL fitter
            try:
                fit_result = self.nlf_wrapper.fit_smpl_model(
                    poses3d=kps_metric,
                    confidences=scores_stack,
                    model_name="smpl",
                    num_iter=cfg.fit_n_iters,
                    beta_regularizer=cfg.fit_beta_regularizer,
                    beta_regularizer2=cfg.fit_beta_regularizer2,
                )

                poses = fit_result['pose']  # (F, 72)
                trans = fit_result['trans']  # (F, 3) in metric
                betas = fit_result['betas']  # (F, 10)

                # Average betas across frames
                avg_betas = betas.mean(dim=0)

                # Compute fitting quality metrics
                trans_range = (trans.max(dim=0).values - trans.min(dim=0).values).cpu()
                trans_mean = trans.mean(dim=0).cpu()
                pose_std = poses.std(dim=0).mean().item()

                print(f"    Human {human_id} SMPL fit stats:")
                print(f"      Trans mean: [{trans_mean[0]:.3f}, {trans_mean[1]:.3f}, {trans_mean[2]:.3f}]")
                print(f"      Trans range: [{trans_range[0]:.3f}, {trans_range[1]:.3f}, {trans_range[2]:.3f}]")
                print(f"      Pose std: {pose_std:.4f}")
                print(f"      Avg betas: {avg_betas[:3].tolist()}")  # First 3 betas

                # ARM DIAGNOSTIC: Detailed per-arm analysis
                # Joint indices: 16=left_shoulder, 17=right_shoulder, 18=left_elbow,
                # 19=right_elbow, 20=left_wrist, 21=right_wrist
                left_arm_indices = [16, 18, 20]  # L_shoulder, L_elbow, L_wrist
                right_arm_indices = [17, 19, 21]  # R_shoulder, R_elbow, R_wrist

                # Confidence analysis
                left_arm_conf = scores_stack[:, left_arm_indices].mean().item()
                right_arm_conf = scores_stack[:, right_arm_indices].mean().item()

                # Position variance analysis (which arm moves more erratically?)
                left_arm_pos = kps_metric[:, left_arm_indices, :]  # (F, 3, 3)
                right_arm_pos = kps_metric[:, right_arm_indices, :]  # (F, 3, 3)

                # Frame-to-frame displacement variance
                left_arm_displacement = torch.norm(left_arm_pos[1:] - left_arm_pos[:-1], dim=-1).mean().item()
                right_arm_displacement = torch.norm(right_arm_pos[1:] - right_arm_pos[:-1], dim=-1).mean().item()

                print(f"      Arm analysis:")
                print(f"        Left arm:  conf={left_arm_conf:.3f}, displacement={left_arm_displacement:.4f}m/frame")
                print(f"        Right arm: conf={right_arm_conf:.3f}, displacement={right_arm_displacement:.4f}m/frame")

                # Flag if one arm is significantly worse
                conf_ratio = max(left_arm_conf, right_arm_conf) / (min(left_arm_conf, right_arm_conf) + 1e-8)
                disp_ratio = max(left_arm_displacement, right_arm_displacement) / (min(left_arm_displacement, right_arm_displacement) + 1e-8)

                if conf_ratio > 1.3 or disp_ratio > 2.0:
                    worse_arm = "LEFT" if left_arm_conf < right_arm_conf or left_arm_displacement > right_arm_displacement else "RIGHT"
                    print(f"        [WARNING] {worse_arm} arm may be less accurate (conf_ratio={conf_ratio:.2f}, disp_ratio={disp_ratio:.2f})")

                # Per-frame arm confidence analysis - find problematic frames
                left_arm_conf_per_frame = scores_stack[:, left_arm_indices].mean(dim=1)  # (F,)
                right_arm_conf_per_frame = scores_stack[:, right_arm_indices].mean(dim=1)  # (F,)

                # Find frames where arm confidence is significantly below average
                left_threshold = left_arm_conf * 0.85  # 15% below average
                right_threshold = right_arm_conf * 0.85

                left_low_conf_frames = torch.where(left_arm_conf_per_frame < left_threshold)[0].tolist()
                right_low_conf_frames = torch.where(right_arm_conf_per_frame < right_threshold)[0].tolist()

                if len(left_low_conf_frames) > 0:
                    print(f"        Left arm low-conf frames ({len(left_low_conf_frames)}): {left_low_conf_frames[:10]}{'...' if len(left_low_conf_frames) > 10 else ''}")
                if len(right_low_conf_frames) > 0:
                    print(f"        Right arm low-conf frames ({len(right_low_conf_frames)}): {right_low_conf_frames[:10]}{'...' if len(right_low_conf_frames) > 10 else ''}")

                # Overall vertex confidence (for arm surface)
                vertex_conf = scores_stack[:, 24:].mean().item()  # Vertices only
                print(f"      Vertex confidence (mean): {vertex_conf:.4f}")

                for idx, timestep in enumerate(timesteps):
                    smpl_results[human_id][timestep] = {
                        'pose': poses[idx].cpu(),
                        'trans': trans[idx].cpu(),
                        'betas': avg_betas.cpu(),
                    }

            except Exception as e:
                print(f"    [ERROR] SMPL fitting failed for human {human_id}: {e}")
                import traceback
                traceback.print_exc()
                continue

        return smpl_results

    def _fix_keypoint_temporal_anomalies(
        self,
        kps_3d: Dict[int, Dict[str, torch.Tensor]],
        kps_3d_scores: Dict[int, Dict[str, torch.Tensor]],
    ) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[int, Dict[str, torch.Tensor]]]:
        """
        Fix 3D keypoint temporal anomalies BEFORE SMPL fitting.

        This is critical for handling triangulation failures due to missing 2D detections.
        When a view is missing, triangulation with only 2 views can produce flipped/rotated
        3D keypoints due to depth ambiguity. We detect and interpolate these bad frames.

        Detection strategy:
        1. Check pelvis (joint 0) position - sudden jumps indicate bad triangulation
        2. Check body orientation via shoulder-pelvis vectors
        3. For frames with anomalies AND low quality (view count/reproj), interpolate

        Args:
            kps_3d: {human_id: {timestep: (N, 3) tensor}}
            kps_3d_scores: {human_id: {timestep: (N,) tensor}}

        Returns:
            Fixed kps_3d and kps_3d_scores
        """
        from scipy.ndimage import median_filter

        # Key joint indices (SMPL 24)
        PELVIS = 0
        LEFT_SHOULDER = 16
        RIGHT_SHOULDER = 17
        LEFT_HIP = 1
        RIGHT_HIP = 2

        for human_id in kps_3d:
            timesteps = sorted(kps_3d[human_id].keys())
            n_frames = len(timesteps)

            if n_frames < 5:
                print(f"  Human {human_id}: Too few frames ({n_frames}) for temporal consistency check")
                continue

            # Extract key joint positions
            pelvis_pos = np.array([kps_3d[human_id][t][PELVIS].numpy() for t in timesteps])  # (F, 3)
            l_shoulder = np.array([kps_3d[human_id][t][LEFT_SHOULDER].numpy() for t in timesteps])
            r_shoulder = np.array([kps_3d[human_id][t][RIGHT_SHOULDER].numpy() for t in timesteps])
            l_hip = np.array([kps_3d[human_id][t][LEFT_HIP].numpy() for t in timesteps])
            r_hip = np.array([kps_3d[human_id][t][RIGHT_HIP].numpy() for t in timesteps])

            # Compute body orientation vector (left-to-right direction)
            # This is perpendicular to facing direction
            shoulder_vec = r_shoulder - l_shoulder  # (F, 3)
            hip_vec = r_hip - l_hip  # (F, 3)

            # Normalize
            shoulder_vec_norm = shoulder_vec / (np.linalg.norm(shoulder_vec, axis=1, keepdims=True) + 1e-8)
            hip_vec_norm = hip_vec / (np.linalg.norm(hip_vec, axis=1, keepdims=True) + 1e-8)

            # Average body orientation
            body_orient = (shoulder_vec_norm + hip_vec_norm) / 2

            # Compute median-filtered versions
            window = 11  # Must be odd
            pelvis_median = np.zeros_like(pelvis_pos)
            orient_median = np.zeros_like(body_orient)
            for axis in range(3):
                pelvis_median[:, axis] = median_filter(pelvis_pos[:, axis], size=window, mode='nearest')
                orient_median[:, axis] = median_filter(body_orient[:, axis], size=window, mode='nearest')
            # Re-normalize orientation median
            orient_median = orient_median / (np.linalg.norm(orient_median, axis=1, keepdims=True) + 1e-8)

            # Compute deviations
            pelvis_deviation = np.linalg.norm(pelvis_pos - pelvis_median, axis=1)  # (F,)

            # Orientation deviation: angle between current and median
            orient_dot = np.sum(body_orient * orient_median, axis=1)
            orient_dot = np.clip(orient_dot, -1, 1)
            orient_deviation_deg = np.arccos(orient_dot) * 180 / np.pi  # (F,) in degrees

            # Get per-frame quality from view count stats
            frame_quality = np.ones(n_frames)  # Default: high quality
            if hasattr(self, '_view_count_stats') and human_id in self._view_count_stats:
                stats_dict = {t: (v, r) for t, v, r in self._view_count_stats[human_id]}
                for i, t in enumerate(timesteps):
                    if t in stats_dict:
                        n_views, reproj = stats_dict[t]
                        # Quality score: lower for fewer views and lower reproj
                        frame_quality[i] = min(n_views / 4.0, 1.0) * min(reproj / 0.5, 1.0)

            # Thresholds (adaptive based on quality)
            pelvis_threshold = 0.05  # 5cm base threshold
            orient_threshold = 20.0  # 20 degree base threshold

            # CRITICAL: Absolute threshold for orientation - catches 360 deg spins
            # Even with high quality, if orientation deviates >60 deg, something is wrong
            # A 360 deg spin over 5 frames means some frames deviate ~180 deg from median
            orient_absolute_threshold = 60.0  # degrees - flag regardless of quality

            # Flag anomalies
            is_anomaly = np.zeros(n_frames, dtype=bool)
            anomaly_reasons = [''] * n_frames

            for i in range(n_frames):
                # Adjust threshold based on quality (lower quality = stricter threshold)
                adj_pelvis_thresh = pelvis_threshold * (0.5 + frame_quality[i])
                adj_orient_thresh = orient_threshold * (0.5 + frame_quality[i])

                pelvis_bad = pelvis_deviation[i] > adj_pelvis_thresh
                orient_bad = orient_deviation_deg[i] > adj_orient_thresh
                low_quality = frame_quality[i] < 0.7

                # CRITICAL FIX: Also flag SEVERE orientation deviation regardless of quality
                # This catches cases where NLF detects wrong orientation in ALL views
                # (which would have high quality but wrong orientation)
                orient_severe = orient_deviation_deg[i] > orient_absolute_threshold

                # Flag if: (deviation + low quality) OR (severe orientation deviation)
                if ((pelvis_bad or orient_bad) and low_quality) or orient_severe:
                    is_anomaly[i] = True
                    reasons = []
                    if pelvis_bad:
                        reasons.append(f"pos={pelvis_deviation[i]:.3f}m")
                    if orient_bad or orient_severe:
                        reasons.append(f"orient={orient_deviation_deg[i]:.1f} deg{'[SEVERE]' if orient_severe else ''}")
                    anomaly_reasons[i] = ', '.join(reasons)

            n_anomalies = np.sum(is_anomaly)

            # Diagnostic output
            print(f"  Human {human_id}: Keypoint temporal analysis")
            print(f"    Pelvis deviation: max={pelvis_deviation.max():.3f}m, mean={pelvis_deviation.mean():.3f}m")
            print(f"    Orient deviation: max={orient_deviation_deg.max():.1f} deg, mean={orient_deviation_deg.mean():.1f} deg")
            print(f"    Quality range: [{frame_quality.min():.2f}, {frame_quality.max():.2f}]")

            if n_anomalies == 0:
                print(f"    No keypoint anomalies detected")
                continue

            # Find contiguous anomaly regions
            anomaly_regions = []
            in_region = False
            region_start = 0
            for i in range(n_frames):
                if is_anomaly[i] and not in_region:
                    in_region = True
                    region_start = i
                elif not is_anomaly[i] and in_region:
                    in_region = False
                    anomaly_regions.append((region_start, i - 1))
            if in_region:
                anomaly_regions.append((region_start, n_frames - 1))

            print(f"    Found {len(anomaly_regions)} anomaly regions ({n_anomalies} frames):")
            for start, end in anomaly_regions:
                frame_indices = list(range(start, end + 1))
                reasons = [anomaly_reasons[i] for i in frame_indices if anomaly_reasons[i]]
                print(f"      Frames {start}-{end}: {reasons[:3]}...")

            # Interpolate anomalous frames
            for start, end in anomaly_regions:
                # Find nearest good frames
                prev_good = start - 1
                while prev_good >= 0 and is_anomaly[prev_good]:
                    prev_good -= 1

                next_good = end + 1
                while next_good < n_frames and is_anomaly[next_good]:
                    next_good += 1

                # Handle edge cases
                if prev_good < 0 and next_good >= n_frames:
                    print(f"      [WARNING] Cannot fix frames {start}-{end}: no good reference frames")
                    continue

                # Get reference keypoints
                if prev_good < 0:
                    ref_start_kps = kps_3d[human_id][timesteps[next_good]]
                    ref_end_kps = ref_start_kps
                    ref_start_scores = kps_3d_scores[human_id][timesteps[next_good]]
                    ref_end_scores = ref_start_scores
                elif next_good >= n_frames:
                    ref_start_kps = kps_3d[human_id][timesteps[prev_good]]
                    ref_end_kps = ref_start_kps
                    ref_start_scores = kps_3d_scores[human_id][timesteps[prev_good]]
                    ref_end_scores = ref_start_scores
                else:
                    ref_start_kps = kps_3d[human_id][timesteps[prev_good]]
                    ref_end_kps = kps_3d[human_id][timesteps[next_good]]
                    ref_start_scores = kps_3d_scores[human_id][timesteps[prev_good]]
                    ref_end_scores = kps_3d_scores[human_id][timesteps[next_good]]

                # Linear interpolation for each frame in the region
                for i in range(start, end + 1):
                    if prev_good < 0:
                        t = 0.0
                    elif next_good >= n_frames:
                        t = 1.0
                    else:
                        t = (i - prev_good) / (next_good - prev_good)

                    # Interpolate keypoints
                    interp_kps = (1 - t) * ref_start_kps + t * ref_end_kps
                    interp_scores = (1 - t) * ref_start_scores + t * ref_end_scores

                    kps_3d[human_id][timesteps[i]] = interp_kps
                    kps_3d_scores[human_id][timesteps[i]] = interp_scores

            print(f"    Fixed {n_anomalies} frames via interpolation")

        # ================================================================
        # ARM DRIFT CORRECTION
        # Detect and fix arm position drift (arm moving when it should stay still)
        # Uses median filter on arm joint positions to snap drifting frames back
        # ================================================================
        ARM_JOINTS = {
            'left': [16, 18, 20],   # left_shoulder, left_elbow, left_wrist
            'right': [17, 19, 21],  # right_shoulder, right_elbow, right_wrist
        }

        for human_id in kps_3d:
            timesteps = sorted(kps_3d[human_id].keys())
            n_frames = len(timesteps)

            if n_frames < 11:
                continue

            for arm_name, arm_joints in ARM_JOINTS.items():
                # Extract arm positions: (F, 3 joints, 3 xyz)
                arm_positions = np.array([
                    kps_3d[human_id][t][arm_joints].numpy()
                    for t in timesteps
                ])  # (F, 3, 3)

                # Apply strong median filter (window=21) to each joint, each axis
                arm_positions_filtered = np.zeros_like(arm_positions)
                for j in range(3):  # 3 joints
                    for axis in range(3):  # xyz
                        arm_positions_filtered[:, j, axis] = median_filter(
                            arm_positions[:, j, axis], size=21, mode='nearest'
                        )

                # Compute deviation from median for each frame
                deviation = np.linalg.norm(
                    arm_positions - arm_positions_filtered, axis=(1, 2)
                )  # (F,)

                # Adaptive threshold: 3x median deviation, at least 0.02m (2cm)
                median_dev = np.median(deviation)
                threshold = max(0.02, 3 * median_dev)

                # Find frames with significant drift
                drift_frames = np.where(deviation > threshold)[0]

                if len(drift_frames) > 0:
                    print(f"    Human {human_id} {arm_name} arm: {len(drift_frames)} drift frames detected")
                    print(f"      Threshold: {threshold:.3f}m, max deviation: {deviation.max():.3f}m")
                    print(f"      Drift frames: {drift_frames.tolist()[:15]}{'...' if len(drift_frames) > 15 else ''}")

                    # Replace drifting frames with median-filtered positions
                    for i in drift_frames:
                        t = timesteps[i]
                        kps = kps_3d[human_id][t].clone()
                        for j_idx, joint_id in enumerate(arm_joints):
                            kps[joint_id] = torch.from_numpy(arm_positions_filtered[i, j_idx]).float()
                        kps_3d[human_id][t] = kps

                    print(f"      Fixed {len(drift_frames)} {arm_name} arm frames")

        return kps_3d, kps_3d_scores

    def _sequential_refine(
        self,
        smpl_results: Dict[int, Dict[str, dict]],
        kps_3d: Dict[int, Dict[str, torch.Tensor]],
        kps_3d_scores: Dict[int, Dict[str, torch.Tensor]],
        global_scale: float,
        n_iters: int = 50,
        lr: float = 0.005,
    ) -> Dict[int, Dict[str, dict]]:
        """
        Re-optimize SMPL poses sequentially with warm-start from previous frame.

        The NLF batch fitter produces good per-frame fits but has no temporal
        consistency - each frame is solved independently, so arm poses can flip
        between frames. This refinement re-optimizes each frame starting from
        the previous frame's solution, naturally keeping the optimizer in the
        same IK basin and eliminating temporal discontinuities.

        For each frame t:
          1. Initialize pose from frame t-1's result (warm-start)
          2. Optimize: min ||SMPL_joints(pose) - target_3d_joints||^2 (weighted)
          3. The optimizer converges to a solution near t-1, preventing flips

        Also does a backward pass (last->first) to handle cases where early
        frames had bad NLF initialization.
        """
        device = self.device

        NUM_JOINTS = 24

        for human_id in smpl_results:
            timesteps = sorted(smpl_results[human_id].keys())
            n_frames = len(timesteps)
            if n_frames < 3:
                continue

            print(f"  Human {human_id}: Sequential refinement ({n_frames} frames, {n_iters} iters/frame)...")

            # Get average betas (fixed across frames)
            avg_betas = smpl_results[human_id][timesteps[0]]['betas'].to(device)

            # Collect NLF-fitted poses as reference
            nlf_poses = torch.stack([smpl_results[human_id][t]['pose'].to(device) for t in timesteps])  # (F, 72)
            nlf_trans = torch.stack([smpl_results[human_id][t]['trans'].to(device) for t in timesteps])  # (F, 3)

            # Collect 3D targets (in metric scale)
            target_joints_list = []
            target_weights_list = []
            for t in timesteps:
                if t in kps_3d[human_id]:
                    kps = kps_3d[human_id][t][:NUM_JOINTS].to(device) * global_scale
                    scores = kps_3d_scores[human_id][t][:NUM_JOINTS].to(device)
                else:
                    kps = torch.zeros(NUM_JOINTS, 3, device=device)
                    scores = torch.zeros(NUM_JOINTS, device=device)
                target_joints_list.append(kps)
                target_weights_list.append(scores)
            target_joints = torch.stack(target_joints_list)  # (F, 24, 3)
            target_weights = torch.stack(target_weights_list)  # (F, 24)

            # Build SMPL params: [scale(1), trans(3), pose(72), betas(10)]
            refined_poses = nlf_poses.clone()
            refined_trans = nlf_trans.clone()

            def fit_single_frame(frame_idx, init_pose, init_trans):
                """Optimize one frame's pose to match 3D joint targets."""
                pose_param = init_pose.clone().detach().requires_grad_(True)
                trans_param = init_trans.clone().detach().requires_grad_(True)

                optimizer = torch.optim.Adam([pose_param, trans_param], lr=lr)

                target_j = target_joints[frame_idx]  # (24, 3)
                weights = target_weights[frame_idx]   # (24,)

                for it in range(n_iters):
                    optimizer.zero_grad()

                    # Build SMPL params
                    smpl_params = torch.cat([
                        torch.ones(1, device=device),  # scale=1 (already in metric)
                        trans_param,
                        pose_param,
                        avg_betas,
                    ]).unsqueeze(0)  # (1, 86)

                    output = self.smpl_model.forward(smpl_params, absolute=True)
                    pred_joints = output['smpl_jnts'][0, :NUM_JOINTS]  # (24, 3)

                    # Weighted joint loss
                    joint_diff = (pred_joints - target_j) ** 2  # (24, 3)
                    loss = (joint_diff.sum(dim=-1) * weights).mean()

                    # Small regularization toward NLF result (prevent drift)
                    reg = 0.01 * ((pose_param - nlf_poses[frame_idx]) ** 2).mean()
                    loss = loss + reg

                    loss.backward()
                    optimizer.step()

                return pose_param.detach(), trans_param.detach()

            # Forward pass: frame 0 -> frame N (warm-start from previous)
            print(f"    Forward pass...")
            for i in range(n_frames):
                if i == 0:
                    init_pose = nlf_poses[0]
                    init_trans = nlf_trans[0]
                else:
                    init_pose = refined_poses[i - 1]
                    init_trans = refined_trans[i - 1]

                pose_opt, trans_opt = fit_single_frame(i, init_pose, init_trans)
                refined_poses[i] = pose_opt
                refined_trans[i] = trans_opt

            # Backward pass: frame N -> frame 0 (catches early-frame errors)
            # Average with forward result for stability
            print(f"    Backward pass...")
            backward_poses = refined_poses.clone()
            backward_trans = refined_trans.clone()
            for i in range(n_frames - 1, -1, -1):
                if i == n_frames - 1:
                    init_pose = refined_poses[-1]
                    init_trans = refined_trans[-1]
                else:
                    init_pose = backward_poses[i + 1]
                    init_trans = backward_trans[i + 1]

                pose_opt, trans_opt = fit_single_frame(i, init_pose, init_trans)
                backward_poses[i] = pose_opt
                backward_trans[i] = trans_opt

            # Average forward and backward passes (bidirectional warm-start)
            # Use axis-angle averaging via quaternion SLERP at t=0.5
            from scipy.spatial.transform import Rotation as R
            for i in range(n_frames):
                # Average body pose (per-joint SLERP)
                for j in range(24):
                    si = j * 3
                    ei = si + 3
                    r_fwd = R.from_rotvec(refined_poses[i, si:ei].cpu().numpy())
                    r_bwd = R.from_rotvec(backward_poses[i, si:ei].cpu().numpy())
                    from scipy.spatial.transform import Slerp
                    slerp = Slerp([0, 1], R.concatenate([r_fwd, r_bwd]))
                    r_avg = slerp(0.5)
                    refined_poses[i, si:ei] = torch.from_numpy(r_avg.as_rotvec()).float().to(device)

                # Average translation
                refined_trans[i] = 0.5 * (refined_trans[i] + backward_trans[i])

            # Compute improvement stats
            nlf_jitter = torch.abs(nlf_poses[1:, 3:] - nlf_poses[:-1, 3:]).mean().item()
            ref_jitter = torch.abs(refined_poses[1:, 3:] - refined_poses[:-1, 3:]).mean().item()
            print(f"    Jitter: NLF={np.degrees(nlf_jitter):.3f} -> Refined={np.degrees(ref_jitter):.3f} deg/frame")

            # Update results
            for idx, t in enumerate(timesteps):
                smpl_results[human_id][t]['pose'] = refined_poses[idx].cpu()
                smpl_results[human_id][t]['trans'] = refined_trans[idx].cpu()

        return smpl_results

    def _apply_temporal_smoothing(
        self,
        smpl_results: Dict[int, Dict[str, dict]],
        pose_sigma: float = 1.0,  # Gaussian sigma for pose smoothing (frames)
        trans_sigma: float = 1.0,  # Gaussian sigma for translation smoothing (frames)
    ) -> Dict[int, Dict[str, dict]]:
        """
        Apply temporal smoothing to SMPL results.

        Simple approach: median filter to remove spikes, then Gaussian smooth.
        """
        from scipy.ndimage import gaussian_filter1d, median_filter
        from scipy.spatial.transform import Rotation as R

        for human_id in smpl_results:
            timesteps = sorted(smpl_results[human_id].keys())
            n_frames = len(timesteps)

            if n_frames < 3:
                print(f"  Human {human_id}: Too few frames ({n_frames}) for smoothing, skipping")
                continue

            # Stack parameters
            poses = torch.stack([smpl_results[human_id][t]['pose'] for t in timesteps], dim=0)  # (F, 72)
            trans = torch.stack([smpl_results[human_id][t]['trans'] for t in timesteps], dim=0)  # (F, 3)
            poses_np = poses.numpy()
            trans_np = trans.numpy()

            # ================================================================
            # GLOBAL ROTATION: Process in quaternion space for proper smoothing
            # ================================================================
            quats = np.zeros((n_frames, 4))
            for i in range(n_frames):
                try:
                    rot = R.from_rotvec(poses_np[i, :3])
                    quats[i] = rot.as_quat()
                except:
                    quats[i] = [0, 0, 0, 1]

            # Ensure quaternion continuity
            for i in range(1, n_frames):
                if np.dot(quats[i], quats[i-1]) < 0:
                    quats[i] = -quats[i]

            # Compute velocity for diagnostics
            velocity = np.zeros(n_frames)
            for i in range(1, n_frames):
                dot = np.clip(np.abs(np.dot(quats[i], quats[i-1])), -1, 1)
                velocity[i] = 2 * np.arccos(dot) * 180 / np.pi

            # Check global rotation magnitude (180 deg singularity detection)
            rot_magnitudes = np.array([np.linalg.norm(poses_np[i, :3]) * 180 / np.pi for i in range(n_frames)])
            near_singularity = np.any((rot_magnitudes > 160) & (rot_magnitudes < 200))

            print(f"  Human {human_id}: glob_rot=[{rot_magnitudes.min():.0f} deg,{rot_magnitudes.max():.0f} deg], "
                  f"max_vel={velocity.max():.1f} deg/f" + (" [WARN]180 deg singularity" if near_singularity else ""))

            # ================================================================
            # GLOBAL ROTATION: Smooth in quaternion space (handles 180 deg singularity)
            # ================================================================
            # Apply median filter to quaternion components
            quats_smooth = np.zeros_like(quats)
            for axis in range(4):
                quats_smooth[:, axis] = median_filter(quats[:, axis], size=5, mode='nearest')
            # Normalize
            quats_smooth = quats_smooth / (np.linalg.norm(quats_smooth, axis=1, keepdims=True) + 1e-8)

            # Gaussian smooth quaternions
            if pose_sigma > 0:
                for axis in range(4):
                    quats_smooth[:, axis] = gaussian_filter1d(quats_smooth[:, axis], sigma=pose_sigma, axis=0, mode='nearest')
            quats_smooth = quats_smooth / (np.linalg.norm(quats_smooth, axis=1, keepdims=True) + 1e-8)

            # Convert back to axis-angle
            for i in range(n_frames):
                try:
                    rot = R.from_quat(quats_smooth[i])
                    poses_np[i, :3] = rot.as_rotvec()
                except:
                    pass

            # ================================================================
            # BODY JOINTS: Simple median + Gaussian (no singularity issues)
            # ================================================================
            for j in range(3, 72):  # Skip global rotation (0:3)
                poses_np[:, j] = median_filter(poses_np[:, j], size=5, mode='nearest')
            if pose_sigma > 0:
                poses_np[:, 3:] = gaussian_filter1d(poses_np[:, 3:], sigma=pose_sigma, axis=0, mode='nearest')

            # ================================================================
            # TRANSLATION: Median filter to remove spikes (e.g., sudden dips)
            # ================================================================
            # Compute vertical velocity to detect spikes
            trans_velocity = np.zeros(n_frames)
            for i in range(1, n_frames):
                trans_velocity[i] = np.abs(trans_np[i, 1] - trans_np[i-1, 1])  # Y-axis change

            max_trans_vel = trans_velocity.max()
            if max_trans_vel > 0.05:  # More than 5cm/frame vertical movement
                print(f"  Human {human_id}: [WARN] High vertical velocity detected: {max_trans_vel:.3f}m/f at frame {np.argmax(trans_velocity)}")

            # Apply median filter to all translation axes (removes spikes)
            for axis in range(3):
                trans_np[:, axis] = median_filter(trans_np[:, axis], size=7, mode='nearest')

            # Gaussian smooth for temporal coherence
            if trans_sigma > 0:
                trans_np = gaussian_filter1d(trans_np, sigma=trans_sigma, axis=0, mode='nearest')

            print(f"  Human {human_id}: {n_frames} frames smoothed")

            # Convert back to torch and update results
            poses_smooth = torch.from_numpy(poses_np).float()
            trans_smooth = torch.from_numpy(trans_np).float()

            for idx, timestep in enumerate(timesteps):
                smpl_results[human_id][timestep]['pose'] = poses_smooth[idx]
                smpl_results[human_id][timestep]['trans'] = trans_smooth[idx]

        return smpl_results

    def _update_merged_result(
        self,
        merged_result: dict,
        smpl_results: Dict[int, Dict[str, dict]],
        global_scale: float,
        human_tracks: Dict[int, dict],
    ) -> dict:
        """
        Update merged_result with NLF-fitted SMPL params.

        Converts from metric space back to PI3 scale.

        SMPL param format: [scale(1), trans(3), pose(72), beta(10)] = 86
        """
        updated_count = 0

        for human_id in smpl_results:
            if human_id not in human_tracks:
                continue

            shot_id = human_tracks[human_id]['shot_id']

            if shot_id not in merged_result:
                continue
            if human_id not in merged_result[shot_id]:
                continue

            for ref_fname, frame_info in human_tracks[human_id]['frames'].items():
                timestep = frame_info['timestep']

                if timestep not in smpl_results[human_id]:
                    continue

                fit_data = smpl_results[human_id][timestep]
                pose = fit_data['pose']  # (72,) world space
                trans = fit_data['trans']  # (3,) metric
                betas = fit_data['betas']  # (10,)

                # Build SMPL param: [scale(1), trans(3), pose(72), beta(10)]
                smpl_params = torch.zeros(86)

                # Scale: to convert metric SMPL -> PI3
                # Metric x (1/global_scale) = PI3
                smpl_params[0] = 1.0 / global_scale

                # Translation: convert from metric to PI3
                smpl_params[1:4] = trans / global_scale

                # Pose: already in world space
                smpl_params[4:76] = pose

                # Betas
                smpl_params[76:86] = betas

                # Update
                if ref_fname in merged_result[shot_id][human_id]:
                    merged_result[shot_id][human_id][ref_fname]['smpl_param'] = smpl_params
                    updated_count += 1

        print(f"  Updated {updated_count} frames in merged_result")
        return merged_result

    def _compute_bone_lengths(self, keypoints: torch.Tensor) -> torch.Tensor:
        """Compute bone lengths from keypoints. (..., 24, 3) -> (..., B)"""
        joint1 = keypoints[..., self.skeleton_connectivity[:, 0], :]
        joint2 = keypoints[..., self.skeleton_connectivity[:, 1], :]
        return torch.norm(joint1 - joint2, dim=-1)

    def _compute_bone_scores(self, confidences: torch.Tensor) -> torch.Tensor:
        """Compute bone scores as geometric mean. (..., 24) -> (..., B)"""
        conf1 = confidences[..., self.skeleton_connectivity[:, 0]]
        conf2 = confidences[..., self.skeleton_connectivity[:, 1]]
        return torch.sqrt(conf1 * conf2 + 1e-8)

    @staticmethod
    def _weighted_median(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Compute per-column weighted medians for tensors shaped (frames, bones)."""
        if values.ndim != 2 or weights.shape != values.shape:
            raise ValueError(
                f"Expected values and weights shaped (frames, bones), got {tuple(values.shape)} and {tuple(weights.shape)}"
            )

        values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        weights = torch.where(
            torch.isfinite(weights) & (weights > 0),
            weights,
            torch.zeros_like(weights),
        )

        sorted_values, order = torch.sort(values, dim=0)
        sorted_weights = torch.gather(weights, dim=0, index=order)
        total_weight = sorted_weights.sum(dim=0)
        cumulative_weight = sorted_weights.cumsum(dim=0)
        cutoff = 0.5 * total_weight

        median_indices = (cumulative_weight >= cutoff.unsqueeze(0)).to(torch.int64).argmax(dim=0)
        bone_indices = torch.arange(values.shape[1], device=values.device)
        medians = sorted_values[median_indices, bone_indices]
        return torch.where(total_weight > 0, medians, torch.zeros_like(medians))

    def _get_smpl_joints(self, betas: torch.Tensor) -> torch.Tensor:
        """Get SMPL 24 joints for given shape parameters. (B, 10) -> (B, 24, 3)"""
        batch_size = betas.shape[0]
        device = betas.device

        # Build SMPL params: [scale(1), trans(3), theta(72), beta(10)]
        smpl_params = torch.zeros(batch_size, 86, device=device)
        smpl_params[:, 0] = 1.0  # scale
        smpl_params[:, 76:86] = betas

        smpl_output = self.smpl_model(smpl_params)
        return smpl_output['smpl_jnts'][:, :24, :]
