"""Bounded SMPL refinement against hard human masks.

This module has one release path:
1. Build per-view observations from human masks, mask contours, and 2D joints.
2. Optimize small SMPL parameter residuals with projected vertices/joints.
3. Accept a candidate only if full-resolution hard-rendered SMPL-vs-mask
   metrics improve.

The optimizer intentionally avoids PyTorch3D soft rendering in the inner loop.
Hard mesh rendering is used only for validation, which is the same signal used
by the downstream diagnostic videos.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


cv2 = None


OP25_TO_SMPL = {
    0: 24,
    1: 12,
    2: 17,
    3: 19,
    4: 21,
    5: 16,
    6: 18,
    7: 20,
    8: 0,
    9: 2,
    10: 5,
    11: 8,
    12: 1,
    13: 4,
    14: 7,
}


def _require_cv2():
    global cv2
    if cv2 is None:
        import cv2 as cv2_module

        cv2 = cv2_module
    return cv2


@dataclass(frozen=True, slots=True)
class MaskRefinementConfig:
    iters: int = 25
    lr: float = 0.02
    max_size: int = 320
    guard_pixels: int = 18
    max_trans: float = 0.06
    max_scale_delta: float = 0.02
    max_root_delta: float = 0.05
    max_pose_delta: float = 0.035
    max_shape_delta: float = 0.06
    vertex_sample_count: int = 768
    contour_sample_count: int = 160
    outside_weight: float = 8.0
    contour_weight: float = 1.5
    keypoint_weight: float = 3.0
    bbox_weight: float = 0.20
    area_weight: float = 0.20
    prior_weight: float = 0.50
    pose_prior_weight: float = 2.0
    shape_prior_weight: float = 4.0
    temporal_weight: float = 0.10
    temporal_window: int = 2
    keypoint_conf_threshold: float = 0.30
    keypoint_huber_delta: float = 0.025
    accept_fp_weight: float = 3.0
    accept_min_views: int = 2
    accept_min_score_improvement: float = 40.0
    accept_min_relative_improvement: float = 0.002
    accept_max_mean_joint_shift: float = 10.0
    accept_max_joint_shift: float = 35.0
    accept_max_pose_delta_norm: float = 0.35
    accept_max_shape_delta_norm: float = 0.25
    accept_keypoint_error_tolerance_px: float = 3.0
    accept_max_keypoint_error_px: float = 40.0
    accept_max_outside_ratio: float = 0.08
    per_view_score_tolerance: float = 80.0
    per_view_missed_tolerance: int = 500
    per_view_outside_tolerance: int = 250
    per_view_coverage_drop_tolerance: float = 0.01
    per_view_area_ratio_drop_tolerance: float = 0.06
    per_view_area_ratio_grow_tolerance: float = 0.08
    per_view_outside_ratio_tolerance: float = 0.02

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MaskObservation:
    assignment: Any
    camdict: dict[str, Any]
    target: Any
    guard_distance: Any
    contour_points: Any
    bbox: Any
    target_bbox_area: float
    keypoint_indices: Any
    keypoint_targets: Any
    keypoint_weights: Any


def refine_aligned_smpl(
    aligned_result: dict,
    data: dict,
    grouped: dict[tuple[str, int], list[Any]],
    smpl_model,
    device,
    config: MaskRefinementConfig,
    smpl_alpha_threshold: int,
    hard_guard_pixels: int,
) -> tuple[dict, list[dict[str, Any]]]:
    """Return a refined copy of ``aligned_result`` and per-record diagnostics."""
    import torch

    _require_cv2()
    refined_result = copy.deepcopy(aligned_result)
    vertex_indices = _sample_vertex_indices(smpl_model, config.vertex_sample_count, device)
    infos: list[dict[str, Any]] = []

    by_frame = _frame_groups(grouped)
    for index, ((shot_id, human_id, reference_frame), assignments) in enumerate(by_frame.items(), start=1):
        frame_data = aligned_result[shot_id][human_id][reference_frame]
        if frame_data.get("smpl_param") is None:
            continue

        observations = _collect_observations(data, assignments, config, device)
        base_param = _as_param_tensor(frame_data["smpl_param"], device)
        temporal_param = _temporal_reference_param(aligned_result, shot_id, human_id, reference_frame, config, device)
        candidate_param, optimize_info = _optimize_candidate(
            base_param=base_param,
            temporal_param=temporal_param,
            observations=observations,
            smpl_model=smpl_model,
            vertex_indices=vertex_indices,
            device=device,
            config=config,
        )

        before_hard = _render_hard_metrics(
            data=data,
            assignments=assignments,
            frame_data=frame_data,
            human_id=human_id,
            smpl_param=base_param.detach().cpu(),
            smpl_model=smpl_model,
            device=device,
            smpl_alpha_threshold=smpl_alpha_threshold,
            guard_pixels=hard_guard_pixels,
            outside_weight=config.accept_fp_weight,
        )
        after_hard = _render_hard_metrics(
            data=data,
            assignments=assignments,
            frame_data=frame_data,
            human_id=human_id,
            smpl_param=candidate_param,
            smpl_model=smpl_model,
            device=device,
            smpl_alpha_threshold=smpl_alpha_threshold,
            guard_pixels=hard_guard_pixels,
            outside_weight=config.accept_fp_weight,
        )
        joint_shift = _joint_shift_metrics(data, assignments, base_param, candidate_param, smpl_model, device)
        accepted, reject_reasons = _accept_candidate(optimize_info, before_hard, after_hard, joint_shift, config)

        refined_result[shot_id][human_id][reference_frame]["smpl_param"] = (
            candidate_param if accepted else base_param.detach().cpu()
        )
        infos.append(
            {
                **optimize_info,
                "shot_id": shot_id,
                "human_id": human_id,
                "reference_frame": reference_frame,
                "assignment_views": sorted({assignment.view_name for assignment in assignments}),
                "num_observations": len(observations),
                "accepted": accepted,
                "reject_reasons": reject_reasons,
                "hard_metrics_before": before_hard["aggregate"],
                "hard_metrics_after": after_hard["aggregate"],
                "per_view_before": before_hard["per_view"],
                "per_view_after": after_hard["per_view"],
                "joint_shift": joint_shift,
            }
        )

        if index % 10 == 0 or index == len(by_frame):
            print(f"[smpl-mask-refine] checked {index}/{len(by_frame)} frame-human records")

    return refined_result, infos


def _frame_groups(grouped: dict[tuple[str, int], list[Any]]) -> dict[tuple[int, int, str], list[Any]]:
    by_frame: dict[tuple[int, int, str], list[Any]] = {}
    for assignments in grouped.values():
        for assignment in assignments:
            key = (assignment.shot_id, assignment.human_id, assignment.reference_fname)
            by_frame.setdefault(key, []).append(assignment)
    return by_frame


def _sample_vertex_indices(smpl_model, count: int, device):
    import torch

    num_verts = int(smpl_model.smpl.v_template.shape[0])
    count = max(1, min(int(count), num_verts))
    indices = torch.linspace(0, num_verts - 1, count, device=device).round().long()
    return torch.unique(indices)


def _collect_observations(data: dict, assignments: list[Any], config: MaskRefinementConfig, device) -> list[MaskObservation]:
    import torch

    observations: list[MaskObservation] = []
    for assignment in assignments:
        image = data["multiview_images"][assignment.view_name][assignment.view_fname]
        shape = image.shape[:2]
        visible = _visible_mask(data, assignment, shape)
        if not visible.any():
            continue

        camdict = data["multiview_cameras"][assignment.view_name][assignment.view_fname]
        scale = _render_scale(camdict, config.max_size)
        scaled_camdict = _scale_camdict(camdict, scale)
        target_size = (int(scaled_camdict["W"]), int(scaled_camdict["H"]))
        target = cv2.resize(visible.astype(np.float32), target_size, interpolation=cv2.INTER_NEAREST) > 0.5
        guard = _dilate(visible, config.guard_pixels)
        guard = cv2.resize(guard.astype(np.float32), target_size, interpolation=cv2.INTER_NEAREST) > 0.5
        contour_points = _sample_contour_points(target, config.contour_sample_count)
        bbox = _mask_bbox(target)
        if bbox is None or contour_points.size == 0:
            continue

        keypoint_indices, keypoint_targets, keypoint_weights = _extract_keypoint_targets(data, assignment, scale, config, device)
        observations.append(
            MaskObservation(
                assignment=assignment,
                camdict=scaled_camdict,
                target=torch.from_numpy(target).float().to(device),
                guard_distance=torch.from_numpy(_outside_distance_map(guard)).float().to(device),
                contour_points=torch.from_numpy(contour_points).float().to(device),
                bbox=torch.from_numpy(bbox).float().to(device),
                target_bbox_area=float(max(bbox[2] * bbox[3], 1.0)),
                keypoint_indices=keypoint_indices,
                keypoint_targets=keypoint_targets,
                keypoint_weights=keypoint_weights,
            )
        )
    return observations


def _extract_keypoint_targets(data: dict, assignment: Any, scale: float, config: MaskRefinementConfig, device):
    import torch

    empty_indices = torch.empty(0, dtype=torch.long, device=device)
    empty_targets = torch.empty(0, 2, dtype=torch.float32, device=device)
    empty_weights = torch.empty(0, dtype=torch.float32, device=device)
    view_result = (
        data.get("multiview_merged_results", {})
        .get(assignment.view_name, {})
        .get(assignment.shot_id, {})
        .get(assignment.view_person_id, {})
        .get(assignment.view_fname)
    )
    if not view_result or view_result.get("body") is None:
        return empty_indices, empty_targets, empty_weights

    body = _as_numpy(view_result["body"])
    if body.ndim != 2 or body.shape[1] < 2:
        return empty_indices, empty_targets, empty_weights

    smpl_indices, targets, weights = [], [], []
    for op25_idx, smpl_idx in OP25_TO_SMPL.items():
        if op25_idx >= body.shape[0]:
            continue
        xy = body[op25_idx, :2].astype(np.float32)
        conf = float(body[op25_idx, 2]) if body.shape[1] >= 3 else 1.0
        if conf < config.keypoint_conf_threshold or not np.isfinite(xy).all() or np.abs(xy).sum() <= 1e-6:
            continue
        smpl_indices.append(smpl_idx)
        targets.append(xy * float(scale))
        weights.append(min(max(conf, 0.0), 1.0))

    if not smpl_indices:
        return empty_indices, empty_targets, empty_weights
    return (
        torch.as_tensor(smpl_indices, dtype=torch.long, device=device),
        torch.as_tensor(np.asarray(targets, dtype=np.float32), dtype=torch.float32, device=device),
        torch.as_tensor(weights, dtype=torch.float32, device=device),
    )


def _optimize_candidate(base_param, temporal_param, observations, smpl_model, vertex_indices, device, config):
    import torch

    if len(observations) < max(config.accept_min_views, 1):
        return base_param.detach().cpu(), {"skipped": True, "reason": "insufficient_views", "views": len(observations)}

    raw_trans = torch.zeros(3, dtype=torch.float32, device=device, requires_grad=config.max_trans > 0)
    raw_scale = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=config.max_scale_delta > 0)
    raw_root = torch.zeros(3, dtype=torch.float32, device=device, requires_grad=config.max_root_delta > 0)
    raw_pose = torch.zeros(69, dtype=torch.float32, device=device, requires_grad=config.max_pose_delta > 0)
    raw_shape = torch.zeros(10, dtype=torch.float32, device=device, requires_grad=config.max_shape_delta > 0)
    params = [p for p in (raw_trans, raw_scale, raw_root, raw_pose, raw_shape) if p.requires_grad]
    if not params:
        return base_param.detach().cpu(), {"skipped": True, "reason": "all_bounds_zero", "views": len(observations)}

    optimizer = torch.optim.Adam(params, lr=config.lr)
    with torch.no_grad():
        initial_loss, initial_stats = _proxy_loss(base_param, observations, smpl_model, vertex_indices, device, config)

    best_objective = float("inf")
    best_param = base_param.detach().clone()
    best_step = -1
    last_stats = {}
    for step in range(max(config.iters, 0)):
        optimizer.zero_grad(set_to_none=True)
        candidate = _compose_refined_param(base_param, raw_trans, raw_scale, raw_root, raw_pose, raw_shape, config)
        loss, last_stats = _proxy_loss(candidate, observations, smpl_model, vertex_indices, device, config)
        total = loss + _residual_prior(raw_trans, raw_scale, raw_root, raw_pose, raw_shape, config) + _temporal_prior(candidate, temporal_param, config)
        total_value = float(total.detach().cpu())
        if total_value < best_objective:
            best_objective = total_value
            best_param = candidate.detach().clone()
            best_step = step
        total.backward()
        optimizer.step()

    with torch.no_grad():
        final_loss, final_stats = _proxy_loss(best_param, observations, smpl_model, vertex_indices, device, config)
        pose_delta_norm = float(torch.linalg.vector_norm(best_param[7:76] - base_param[7:76]).detach().cpu())
        shape_delta_norm = float(torch.linalg.vector_norm(best_param[76:86] - base_param[76:86]).detach().cpu())

    return best_param.detach().cpu(), {
        "skipped": False,
        "views": len(observations),
        "loss_initial": float(initial_loss.detach().cpu()),
        "loss_final": float(final_loss.detach().cpu()),
        "best_objective": best_objective,
        "best_step": best_step,
        "stats_initial": initial_stats,
        "stats_final": final_stats or last_stats,
        "trans_delta": (best_param[1:4] - base_param[1:4]).detach().cpu().numpy().tolist(),
        "root_delta": (best_param[4:7] - base_param[4:7]).detach().cpu().numpy().tolist(),
        "pose_delta_norm": pose_delta_norm,
        "shape_delta_norm": shape_delta_norm,
        "scale_multiplier": float((best_param[0] / base_param[0].clamp(min=1e-8)).detach().cpu()),
    }


def _proxy_loss(smpl_param, observations, smpl_model, vertex_indices, device, config):
    import torch
    import torch.nn.functional as F

    smpl_output = smpl_model(smpl_param.unsqueeze(0))
    verts_world = smpl_output["smpl_verts"][0][vertex_indices]
    joints_world = smpl_output["smpl_jnts"][0]
    losses = []
    stats = {"outside": [], "contour": [], "keypoint": [], "keypoint_px": [], "bbox": [], "area": []}

    for obs in observations:
        xy, valid = _project_world_points(verts_world, obs.camdict, device)
        valid_xy = xy[valid]
        if valid_xy.numel() == 0:
            losses.append(torch.ones((), dtype=torch.float32, device=device) * 100.0)
            continue

        outside_dist = _sample_map(obs.guard_distance, valid_xy)
        outside = outside_dist.pow(2).mean() + 0.25 * _out_of_bounds_penalty(valid_xy, obs.camdict).pow(2).mean()

        normalizer = float(max(obs.camdict["W"], obs.camdict["H"]))
        contour_dist = torch.cdist(obs.contour_points, valid_xy).min(dim=1).values / max(normalizer, 1.0)
        contour = F.smooth_l1_loss(contour_dist, torch.zeros_like(contour_dist), beta=0.015)

        pred_bbox = _bbox_from_points(valid_xy)
        image_size = torch.tensor([obs.camdict["W"], obs.camdict["H"]], dtype=torch.float32, device=device)
        bbox_center = (((pred_bbox[:2] - obs.bbox[:2]) / image_size) ** 2).sum()
        bbox_size = torch.log(pred_bbox[2:].clamp(min=1.0) / obs.bbox[2:].clamp(min=1.0)).pow(2).sum()
        bbox = bbox_center + 0.05 * bbox_size
        area = torch.log((pred_bbox[2] * pred_bbox[3]).clamp(min=1.0) / obs.target_bbox_area).pow(2)
        keypoint, keypoint_px = _keypoint_reprojection_loss(joints_world, obs, device, config)

        losses.append(
            config.outside_weight * outside
            + config.contour_weight * contour
            + config.keypoint_weight * keypoint
            + config.bbox_weight * bbox
            + config.area_weight * area
        )
        stats["outside"].append(outside.detach())
        stats["contour"].append(contour.detach())
        stats["keypoint"].append(keypoint.detach())
        if keypoint_px is not None:
            stats["keypoint_px"].append(keypoint_px.detach())
        stats["bbox"].append(bbox.detach())
        stats["area"].append(area.detach())

    total = torch.stack(losses).mean()
    mean_stats = {key: float(torch.stack(values).mean().detach().cpu()) for key, values in stats.items() if values}
    return total, mean_stats


def _keypoint_reprojection_loss(joints_world, obs, device, config):
    import torch
    import torch.nn.functional as F

    if obs.keypoint_indices.numel() == 0:
        return torch.zeros((), dtype=torch.float32, device=device), None
    valid_indices = obs.keypoint_indices < joints_world.shape[0]
    if not valid_indices.any():
        return torch.zeros((), dtype=torch.float32, device=device), None

    indices = obs.keypoint_indices[valid_indices]
    targets = obs.keypoint_targets[valid_indices]
    weights = obs.keypoint_weights[valid_indices]
    projected, in_front = _project_world_points(joints_world[indices], obs.camdict, device)
    if not in_front.any():
        return torch.zeros((), dtype=torch.float32, device=device), None

    projected = projected[in_front]
    targets = targets[in_front]
    weights = weights[in_front]
    pixel_error = torch.linalg.vector_norm(projected - targets, dim=-1)
    normalizer = float(max(obs.camdict["W"], obs.camdict["H"]))
    normalized = pixel_error / max(normalizer, 1.0)
    loss = F.smooth_l1_loss(normalized * weights, torch.zeros_like(normalized), beta=config.keypoint_huber_delta)
    mean_px = (pixel_error * weights).sum() / weights.sum().clamp(min=1e-6)
    return loss, mean_px


def _compose_refined_param(base_param, raw_trans, raw_scale, raw_root, raw_pose, raw_shape, config):
    import torch

    refined = base_param.clone()
    if config.max_trans > 0:
        refined[1:4] = base_param[1:4] + config.max_trans * torch.tanh(raw_trans)
    if config.max_scale_delta > 0:
        refined[0] = base_param[0] * (1.0 + config.max_scale_delta * torch.tanh(raw_scale)[0])
    if config.max_root_delta > 0:
        refined[4:7] = base_param[4:7] + config.max_root_delta * torch.tanh(raw_root)
    if config.max_pose_delta > 0:
        refined[7:76] = base_param[7:76] + config.max_pose_delta * torch.tanh(raw_pose)
    if config.max_shape_delta > 0:
        refined[76:86] = base_param[76:86] + config.max_shape_delta * torch.tanh(raw_shape)
    return refined


def _residual_prior(raw_trans, raw_scale, raw_root, raw_pose, raw_shape, config):
    import torch

    terms = []
    if raw_trans.requires_grad:
        terms.append(torch.tanh(raw_trans).pow(2).mean() * config.prior_weight)
    if raw_scale.requires_grad:
        terms.append(torch.tanh(raw_scale).pow(2).mean() * config.prior_weight)
    if raw_root.requires_grad:
        terms.append(torch.tanh(raw_root).pow(2).mean() * config.prior_weight)
    if raw_pose.requires_grad:
        terms.append(torch.tanh(raw_pose).pow(2).mean() * config.pose_prior_weight)
    if raw_shape.requires_grad:
        terms.append(torch.tanh(raw_shape).pow(2).mean() * config.shape_prior_weight)
    return torch.stack(terms).sum() if terms else torch.zeros((), dtype=torch.float32, device=raw_trans.device)


def _temporal_reference_param(aligned_result, shot_id, human_id, reference_frame, config, device):
    import torch

    if config.temporal_weight <= 0 or config.temporal_window <= 0:
        return None
    center = _frame_number(reference_frame)
    neighbors = []
    for frame_name, frame_data in aligned_result.get(shot_id, {}).get(human_id, {}).items():
        if frame_name == reference_frame or frame_data.get("smpl_param") is None:
            continue
        if 0 < abs(_frame_number(frame_name) - center) <= config.temporal_window:
            neighbors.append(_as_param_tensor(frame_data["smpl_param"], device))
    return torch.stack(neighbors).mean(dim=0) if neighbors else None


def _temporal_prior(candidate_param, temporal_param, config):
    import torch

    if temporal_param is None or config.temporal_weight <= 0:
        return torch.zeros((), dtype=torch.float32, device=candidate_param.device)
    pose = (candidate_param[4:76] - temporal_param[4:76]).pow(2).mean()
    shape = (candidate_param[76:86] - temporal_param[76:86]).pow(2).mean()
    trans = (candidate_param[1:4] - temporal_param[1:4]).pow(2).mean()
    return config.temporal_weight * (pose + shape + 0.25 * trans)


def _accept_candidate(optimize_info, before, after, joint_shift, config):
    reasons = []
    if optimize_info.get("skipped"):
        reasons.append(str(optimize_info.get("reason", "skipped")))
    initial_kp = float(optimize_info.get("stats_initial", {}).get("keypoint_px", 0.0))
    final_kp = float(optimize_info.get("stats_final", {}).get("keypoint_px", 0.0))
    if final_kp > max(config.accept_max_keypoint_error_px, initial_kp + config.accept_keypoint_error_tolerance_px):
        reasons.append("keypoint_reprojection_worse")
    if float(optimize_info.get("pose_delta_norm", 0.0)) > config.accept_max_pose_delta_norm:
        reasons.append("pose_delta_too_large")
    if float(optimize_info.get("shape_delta_norm", 0.0)) > config.accept_max_shape_delta_norm:
        reasons.append("shape_delta_too_large")

    before_total = float(before["aggregate"]["score"])
    after_total = float(after["aggregate"]["score"])
    min_improvement = max(config.accept_min_score_improvement, before_total * config.accept_min_relative_improvement)
    if after_total > before_total - min_improvement:
        reasons.append("insufficient_total_improvement")
    if int(after["aggregate"]["missed_visible_pixels"]) > int(before["aggregate"]["missed_visible_pixels"]):
        reasons.append("total_visible_coverage_worse")
    if float(after["aggregate"]["outside_ratio"]) > max(
        config.accept_max_outside_ratio,
        float(before["aggregate"]["outside_ratio"]) + config.per_view_outside_ratio_tolerance,
    ):
        reasons.append("total_outside_ratio_too_large")
    if float(joint_shift["mean_joint_shift_px"]) > config.accept_max_mean_joint_shift:
        reasons.append("mean_joint_shift_too_large")
    if float(joint_shift["max_joint_shift_px"]) > config.accept_max_joint_shift:
        reasons.append("max_joint_shift_too_large")

    for key, before_view in before["per_view"].items():
        after_view = after["per_view"].get(key)
        if after_view is None:
            reasons.append(f"{key}:missing_after_metric")
            continue
        if after_view["score"] > before_view["score"] + config.per_view_score_tolerance:
            reasons.append(f"{key}:score_worse")
        if after_view["missed_visible_pixels"] > before_view["missed_visible_pixels"] + config.per_view_missed_tolerance:
            reasons.append(f"{key}:visible_coverage_worse")
        if after_view["outside_visible_guard_pixels"] > before_view["outside_visible_guard_pixels"] + config.per_view_outside_tolerance:
            reasons.append(f"{key}:outside_guard_worse")
        if after_view["visible_recall"] + config.per_view_coverage_drop_tolerance < before_view["visible_recall"]:
            reasons.append(f"{key}:coverage_ratio_worse")
        if after_view["outside_ratio"] > max(
            config.accept_max_outside_ratio,
            before_view["outside_ratio"] + config.per_view_outside_ratio_tolerance,
        ):
            reasons.append(f"{key}:outside_ratio_too_large")
        if after_view["area_ratio"] < before_view["area_ratio"] - config.per_view_area_ratio_drop_tolerance:
            reasons.append(f"{key}:too_small")
        if after_view["area_ratio"] > before_view["area_ratio"] + config.per_view_area_ratio_grow_tolerance:
            reasons.append(f"{key}:too_large")
    return len(reasons) == 0, reasons


def _render_hard_metrics(data, assignments, frame_data, human_id, smpl_param, smpl_model, device, smpl_alpha_threshold, guard_pixels, outside_weight):
    from studiorecon.gaussian.rendering.smpl_renderer import render_smpl

    if not assignments:
        return {"aggregate": _aggregate_hard_records([], outside_weight), "per_view": {}}
    shot_id = assignments[0].shot_id
    shot_dicts = {shot_id: {human_id: {}}}
    camdicts = {}
    for assignment in assignments:
        candidate_frame = dict(frame_data)
        candidate_frame["smpl_param"] = _as_param_tensor(smpl_param, device="cpu")
        shot_dicts[shot_id][human_id][assignment.view_fname] = candidate_frame
        camdicts[assignment.view_fname] = data["multiview_cameras"][assignment.view_name][assignment.view_fname]

    _, alphas = render_smpl(camdicts, shot_dicts, smpl_model, device)
    records = []
    for assignment in assignments:
        image = data["multiview_images"][assignment.view_name][assignment.view_fname]
        shape = image.shape[:2]
        visible = _visible_mask(data, assignment, shape)
        smpl = _alpha_mask(alphas.get(assignment.view_fname), shape, smpl_alpha_threshold)
        records.append(_hard_record(assignment, visible, smpl, guard_pixels, outside_weight))
    return {"aggregate": _aggregate_hard_records(records, outside_weight), "per_view": {r["key"]: r for r in records}}


def _hard_record(assignment, visible, smpl, guard_pixels, outside_weight):
    visible_guard = _dilate(visible, guard_pixels)
    visible_pixels = int(visible.sum())
    smpl_pixels = int(smpl.sum())
    overlap = int((visible & smpl).sum())
    missed = int((visible & ~smpl).sum())
    outside = int((smpl & ~visible_guard).sum())
    union = int((visible | smpl).sum())
    return {
        "key": f"{assignment.view_name}/{assignment.view_fname}",
        "view": assignment.view_name,
        "frame": assignment.view_fname,
        "visible_pixels": visible_pixels,
        "smpl_pixels": smpl_pixels,
        "overlap_pixels": overlap,
        "missed_visible_pixels": missed,
        "outside_visible_guard_pixels": outside,
        "visible_recall": float(overlap / visible_pixels) if visible_pixels > 0 else 0.0,
        "visible_iou": float(overlap / union) if union > 0 else 0.0,
        "outside_ratio": float(outside / smpl_pixels) if smpl_pixels > 0 else 0.0,
        "area_ratio": float(smpl_pixels / visible_pixels) if visible_pixels > 0 else 0.0,
        "score": float(missed) + outside_weight * float(outside),
    }


def _aggregate_hard_records(records, outside_weight):
    visible = sum(int(r["visible_pixels"]) for r in records)
    smpl = sum(int(r["smpl_pixels"]) for r in records)
    overlap = sum(int(r["overlap_pixels"]) for r in records)
    missed = sum(int(r["missed_visible_pixels"]) for r in records)
    outside = sum(int(r["outside_visible_guard_pixels"]) for r in records)
    union = visible + smpl - overlap
    return {
        "views": len(records),
        "visible_pixels": visible,
        "smpl_pixels": smpl,
        "overlap_pixels": overlap,
        "missed_visible_pixels": missed,
        "outside_visible_guard_pixels": outside,
        "visible_recall": float(overlap / visible) if visible > 0 else 0.0,
        "visible_iou": float(overlap / union) if union > 0 else 0.0,
        "outside_ratio": float(outside / smpl) if smpl > 0 else 0.0,
        "area_ratio": float(smpl / visible) if visible > 0 else 0.0,
        "score": float(missed) + outside_weight * float(outside),
    }


def _joint_shift_metrics(data, assignments, base_param, candidate_param, smpl_model, device):
    import torch

    with torch.no_grad():
        base_joints = smpl_model(_as_param_tensor(base_param, device).unsqueeze(0))["smpl_jnts"][0]
        candidate_joints = smpl_model(_as_param_tensor(candidate_param, device).unsqueeze(0))["smpl_jnts"][0]
        shifts = []
        for assignment in assignments:
            camdict = data["multiview_cameras"][assignment.view_name][assignment.view_fname]
            base_xy, base_valid = _project_world_points(base_joints, camdict, device)
            candidate_xy, candidate_valid = _project_world_points(candidate_joints, camdict, device)
            valid = base_valid & candidate_valid
            if valid.any():
                shifts.append(torch.linalg.vector_norm(candidate_xy[valid] - base_xy[valid], dim=-1))
        if not shifts:
            return {"joint_shift_observations": 0, "mean_joint_shift_px": float("inf"), "max_joint_shift_px": float("inf")}
        all_shifts = torch.cat(shifts)
        return {
            "joint_shift_observations": int(all_shifts.numel()),
            "mean_joint_shift_px": float(all_shifts.mean().detach().cpu()),
            "max_joint_shift_px": float(all_shifts.max().detach().cpu()),
        }


def _sample_map(image, xy):
    import torch
    import torch.nn.functional as F

    height, width = image.shape
    x = 2.0 * xy[:, 0] / max(float(width - 1), 1.0) - 1.0
    y = 2.0 * xy[:, 1] / max(float(height - 1), 1.0) - 1.0
    grid = torch.stack([x, y], dim=-1).view(1, 1, -1, 2)
    return F.grid_sample(image.view(1, 1, height, width), grid, align_corners=True, padding_mode="border").view(-1)


def _out_of_bounds_penalty(xy, camdict):
    import torch

    width = float(camdict["W"])
    height = float(camdict["H"])
    x, y = xy[:, 0], xy[:, 1]
    return (torch.relu(-x) + torch.relu(x - (width - 1.0)) + torch.relu(-y) + torch.relu(y - (height - 1.0))) / max(width, height, 1.0)


def _bbox_from_points(xy):
    import torch

    x0, y0 = xy.min(dim=0).values
    x1, y1 = xy.max(dim=0).values
    return torch.stack([(x0 + x1) * 0.5, (y0 + y1) * 0.5, torch.clamp(x1 - x0, min=1.0), torch.clamp(y1 - y0, min=1.0)])


def _world_to_camera(points_world, camdict, device):
    import torch

    w2c = torch.as_tensor(camdict["w2c"], dtype=torch.float32, device=device)
    points_homo = torch.cat([points_world, torch.ones_like(points_world[..., :1])], dim=-1)
    points_cam = torch.matmul(points_homo, w2c.T)
    return points_cam[..., :3] / (points_cam[..., 3:] + 1e-9)


def _project_world_points(points_world, camdict, device):
    import torch

    points_cam = _world_to_camera(points_world, camdict, device)
    z = points_cam[:, 2]
    valid = z > 1e-4
    fx = float(camdict.get("fx", camdict.get("f")))
    fy = float(camdict.get("fy", camdict.get("f")))
    x = fx * (points_cam[:, 0] / z.clamp(min=1e-4)) + float(camdict["cx"])
    y = fy * (points_cam[:, 1] / z.clamp(min=1e-4)) + float(camdict["cy"])
    return torch.stack([x, y], dim=-1), valid


def _outside_distance_map(guard):
    outside = (~guard).astype(np.uint8)
    dist = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
    return (dist / max(float(max(guard.shape)), 1.0)).astype(np.float32)


def _sample_contour_points(mask, max_points):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.float32)
    points = np.concatenate([contour.reshape(-1, 2) for contour in contours], axis=0).astype(np.float32)
    if len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, max_points).round().astype(np.int64)
    return points[indices]


def _mask_bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    return np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5, max(1.0, x1 - x0 + 1.0), max(1.0, y1 - y0 + 1.0)], dtype=np.float32)


def _scale_camdict(camdict, scale):
    if scale == 1.0:
        return camdict
    scaled = dict(camdict)
    scaled["H"] = max(1, int(round(float(camdict["H"]) * scale)))
    scaled["W"] = max(1, int(round(float(camdict["W"]) * scale)))
    scaled["fx"] = float(camdict["fx"]) * scale
    scaled["fy"] = float(camdict["fy"]) * scale
    scaled["cx"] = float(camdict["cx"]) * scale
    scaled["cy"] = float(camdict["cy"]) * scale
    if "intrinsic" in camdict:
        intrinsic = np.array(camdict["intrinsic"], copy=True)
        intrinsic[0, 0] *= scale
        intrinsic[1, 1] *= scale
        intrinsic[0, 2] *= scale
        intrinsic[1, 2] *= scale
        scaled["intrinsic"] = intrinsic
    return scaled


def _render_scale(camdict, max_size):
    longest = max(int(camdict["H"]), int(camdict["W"]))
    return 1.0 if longest <= max_size else float(max_size) / float(longest)


def _visible_mask(data, assignment, shape):
    mask = data["multiview_masks"][assignment.view_name][assignment.shot_id][assignment.view_person_id][assignment.view_fname]
    return _as_bool_mask(mask, shape)


def _as_bool_mask(mask, shape):
    if mask is None:
        return np.zeros(shape, dtype=bool)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape != shape:
        mask = cv2.resize(mask.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > 0.5


def _alpha_mask(alpha, shape, threshold):
    if alpha is None:
        return np.zeros(shape, dtype=bool)
    if alpha.ndim == 3:
        alpha = alpha[..., 0]
    if alpha.shape != shape:
        alpha = cv2.resize(alpha.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return alpha > threshold


def _dilate(mask, pixels):
    if pixels <= 0:
        return mask.astype(bool)
    kernel = np.ones((2 * pixels + 1, 2 * pixels + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1) > 0


def _frame_number(frame_name):
    try:
        return int(frame_name.split("_")[-1])
    except ValueError:
        return 0


def _as_param_tensor(smpl_param, device):
    import torch

    tensor = smpl_param if isinstance(smpl_param, torch.Tensor) else torch.as_tensor(smpl_param)
    tensor = tensor.detach().clone().float()
    while tensor.ndim > 1:
        tensor = tensor[0]
    return tensor.to(device)


def _as_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)
