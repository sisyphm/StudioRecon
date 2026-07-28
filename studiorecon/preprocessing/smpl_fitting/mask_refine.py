"""Build conservative human support masks and optional bounded SMPL refinement."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from studiorecon.preprocessing.smpl_fitting.smpl_mask_refinement import (
    MaskRefinementConfig,
    refine_aligned_smpl,
)


cv2 = None


def _require_cv2():
    global cv2
    if cv2 is None:
        import cv2 as cv2_module

        cv2 = cv2_module
    return cv2


@dataclass(frozen=True, slots=True)
class FrameAssignment:
    shot_id: int
    human_id: int
    reference_fname: str
    view_name: str
    view_fname: str
    view_person_id: int


def _smpl_root(path: Path) -> Path:
    return path.parent if path.is_file() else path


def _view_from_frame_name(fname: str) -> str:
    parts = fname.split("_")
    if len(parts) >= 3 and parts[0] == "view":
        return f"{parts[0]}_{parts[1]}"
    raise ValueError(f"Cannot parse view name from frame: {fname}")


def _frame_index(fname: str) -> str:
    return fname.split("_")[-1]


def _as_bool_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.zeros(shape, dtype=bool)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape != shape:
        mask = cv2.resize(mask.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > 0.5


def _mask_to_uint8(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.uint8) * 255)


def _morph(mask: np.ndarray, op: str, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return mask
    kernel_size = 2 * pixels + 1
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    if op == "dilate":
        return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1) > 0
    if op == "close":
        return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    raise ValueError(f"Unknown morphology op: {op}")


def _build_support_mask(
    visible_mask: np.ndarray,
    smpl_mask: np.ndarray,
    smpl_dilation: int,
    smpl_guard_pixels: int,
    close_pixels: int,
    support_mode: str,
) -> np.ndarray:
    if support_mode == "visible":
        support = visible_mask.copy()
    elif support_mode == "visible-smpl-union":
        support = visible_mask | _morph(smpl_mask, "dilate", smpl_dilation)
    elif support_mode == "visible-guarded-smpl":
        visible_guard = _morph(visible_mask, "dilate", smpl_guard_pixels)
        smpl_support = _morph(smpl_mask, "dilate", smpl_dilation) & visible_guard
        support = visible_mask | smpl_support
    else:
        raise ValueError(f"Unknown support mode: {support_mode}")

    support = _morph(support, "close", close_pixels)
    if support_mode == "visible-guarded-smpl":
        close_guard = _morph(visible_mask, "dilate", smpl_guard_pixels + close_pixels)
        support = visible_mask | (support & close_guard)
    return support | visible_mask


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def _compute_metrics(
    visible_mask: np.ndarray,
    smpl_mask: np.ndarray,
    support_mask: np.ndarray,
    guard_pixels: int,
) -> dict[str, float | int]:
    visible = visible_mask.astype(bool)
    smpl = smpl_mask.astype(bool)
    support = support_mask.astype(bool)
    visible_guard = _morph(visible, "dilate", guard_pixels)

    visible_pixels = int(visible.sum())
    smpl_pixels = int(smpl.sum())
    support_pixels = int(support.sum())
    missed_before = int((visible & ~smpl).sum())
    missed_after = int((visible & ~support).sum())
    extra_before = int((smpl & ~visible_guard).sum())
    extra_after = int((support & ~visible_guard).sum())
    union_before = int((visible | smpl).sum())
    union_after = int((visible | support).sum())
    overlap_before = int((visible & smpl).sum())
    overlap_after = int((visible & support).sum())

    return {
        "visible_pixels": visible_pixels,
        "smpl_pixels": smpl_pixels,
        "support_pixels": support_pixels,
        "visible_recall_before": _safe_ratio(overlap_before, visible_pixels),
        "visible_recall_after": _safe_ratio(overlap_after, visible_pixels),
        "visible_iou_before": _safe_ratio(overlap_before, union_before),
        "visible_iou_after": _safe_ratio(overlap_after, union_after),
        "missed_visible_pixels_before": missed_before,
        "missed_visible_pixels_after": missed_after,
        "outside_visible_guard_pixels_before": extra_before,
        "outside_visible_guard_pixels_after": extra_after,
        "support_to_visible_area": _safe_ratio(support_pixels, visible_pixels),
    }


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _sum_metric(records: list[dict[str, Any]], key: str) -> int:
    return int(sum(int(record[key]) for record in records))


def _aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, float | int]:
    return {
        "frames": len(records),
        "visible_pixels": _sum_metric(records, "visible_pixels"),
        "smpl_pixels": _sum_metric(records, "smpl_pixels"),
        "support_pixels": _sum_metric(records, "support_pixels"),
        "visible_recall_before": _mean([float(r["visible_recall_before"]) for r in records]),
        "visible_recall_after": _mean([float(r["visible_recall_after"]) for r in records]),
        "visible_iou_before": _mean([float(r["visible_iou_before"]) for r in records]),
        "visible_iou_after": _mean([float(r["visible_iou_after"]) for r in records]),
        "missed_visible_pixels_before": _sum_metric(records, "missed_visible_pixels_before"),
        "missed_visible_pixels_after": _sum_metric(records, "missed_visible_pixels_after"),
        "outside_visible_guard_pixels_before": _sum_metric(records, "outside_visible_guard_pixels_before"),
        "outside_visible_guard_pixels_after": _sum_metric(records, "outside_visible_guard_pixels_after"),
        "support_to_visible_area": _mean([float(r["support_to_visible_area"]) for r in records]),
    }


def _aggregate_refined_smpl_metrics(records: list[dict[str, Any]]) -> dict[str, float | int]:
    refined_records = [record for record in records if "refined_visible_recall_after" in record]
    if not refined_records:
        return {"frames": 0}
    return {
        "frames": len(refined_records),
        "visible_recall_before": _mean([float(r["refined_visible_recall_before"]) for r in refined_records]),
        "visible_recall_after": _mean([float(r["refined_visible_recall_after"]) for r in refined_records]),
        "visible_iou_before": _mean([float(r["refined_visible_iou_before"]) for r in refined_records]),
        "visible_iou_after": _mean([float(r["refined_visible_iou_after"]) for r in refined_records]),
        "missed_visible_pixels_before": int(sum(int(r["refined_missed_visible_pixels_before"]) for r in refined_records)),
        "missed_visible_pixels_after": int(sum(int(r["refined_missed_visible_pixels_after"]) for r in refined_records)),
        "outside_visible_guard_pixels_before": int(sum(int(r["refined_outside_visible_guard_pixels_before"]) for r in refined_records)),
        "outside_visible_guard_pixels_after": int(sum(int(r["refined_outside_visible_guard_pixels_after"]) for r in refined_records)),
        "refined_smpl_to_visible_area": _mean([float(r["refined_smpl_to_visible_area"]) for r in refined_records]),
    }


def _collect_assignments(
    aligned_result: dict,
    multiview_images: dict,
    multiview_cameras: dict,
    multiview_masks: dict,
    selected_views: set[str] | None,
    frame_stride: int,
    max_frames_per_view: int | None,
) -> dict[tuple[str, int], list[FrameAssignment]]:
    by_view_frame: dict[str, set[str]] = {}
    assignments: list[FrameAssignment] = []

    for shot_id, shot_dict in sorted(aligned_result.items()):
        for human_id, human_frames in sorted(shot_dict.items()):
            for reference_fname, frame_data in sorted(human_frames.items()):
                frame_idx = _frame_index(reference_fname)
                view_person_map = frame_data.get("view_person_map", {})
                for view_name, view_person_id in sorted(view_person_map.items()):
                    if selected_views is not None and view_name not in selected_views:
                        continue
                    view_fname = f"{view_name}_{frame_idx}"
                    if view_name not in multiview_images or view_fname not in multiview_images[view_name]:
                        continue
                    if view_name not in multiview_cameras or view_fname not in multiview_cameras[view_name]:
                        continue
                    if view_name not in multiview_masks:
                        continue
                    if shot_id not in multiview_masks[view_name]:
                        continue
                    if view_person_id not in multiview_masks[view_name][shot_id]:
                        continue
                    if view_fname not in multiview_masks[view_name][shot_id][view_person_id]:
                        continue
                    by_view_frame.setdefault(view_name, set()).add(view_fname)
                    assignments.append(
                        FrameAssignment(
                            shot_id=int(shot_id),
                            human_id=int(human_id),
                            reference_fname=reference_fname,
                            view_name=view_name,
                            view_fname=view_fname,
                            view_person_id=int(view_person_id),
                        )
                    )

    selected_frames: dict[str, set[str]] = {}
    for view_name, frame_names in by_view_frame.items():
        names = sorted(frame_names)
        if frame_stride > 1:
            names = names[::frame_stride]
        if max_frames_per_view is not None:
            names = names[:max_frames_per_view]
        selected_frames[view_name] = set(names)

    grouped: dict[tuple[str, int], list[FrameAssignment]] = {}
    for assignment in assignments:
        if assignment.view_fname not in selected_frames.get(assignment.view_name, set()):
            continue
        grouped.setdefault((assignment.view_name, assignment.human_id), []).append(assignment)
    return grouped


def _smpl_param_to_numpy(smpl_param: Any) -> np.ndarray:
    import torch

    tensor = smpl_param if isinstance(smpl_param, torch.Tensor) else torch.as_tensor(smpl_param)
    tensor = tensor.detach().cpu().float()
    while tensor.ndim > 1:
        tensor = tensor[0]
    return tensor.numpy().astype(np.float32)


def _save_refined_smpl_outputs(refinement_dir: Path, humans_dir: Path, refined_result: dict) -> None:
    refined_root = refinement_dir / "refined_smpl"
    if refined_root.exists():
        shutil.rmtree(refined_root)
    refined_root.mkdir(parents=True, exist_ok=True)

    with open(refinement_dir / "refined_aligned_result.pkl", "wb") as file:
        pickle.dump(refined_result, file)

    for shot_dict in refined_result.values():
        for human_id, person_dict in sorted(shot_dict.items()):
            original_optimized = humans_dir / f"{human_id:03d}" / "optimized.pkl"
            if not original_optimized.exists():
                continue
            with open(original_optimized, "rb") as file:
                optimized = pickle.load(file)
            for frame_name, frame_data in person_dict.items():
                if frame_name not in optimized:
                    continue
                smpl_param = _smpl_param_to_numpy(frame_data["smpl_param"])
                optimized[frame_name]["smpl_param"] = smpl_param[None]
            human_refined_dir = refined_root / f"{human_id:03d}"
            human_refined_dir.mkdir(parents=True, exist_ok=True)
            with open(human_refined_dir / "optimized.pkl", "wb") as file:
                pickle.dump(optimized, file)
            canonical = humans_dir / f"{human_id:03d}" / "canonical.txt"
            if canonical.exists():
                shutil.copy2(canonical, human_refined_dir / "canonical.txt")


def _render_alphas_for_view_human(
    aligned_result: dict,
    assignments: list[FrameAssignment],
    multiview_cameras: dict,
    smpl_model,
    device,
) -> dict[str, np.ndarray]:
    from studiorecon.gaussian.rendering.smpl_renderer import render_smpl

    if not assignments:
        return {}

    alphas: dict[str, np.ndarray] = {}
    assignments_by_shot: dict[int, list[FrameAssignment]] = {}
    for assignment in assignments:
        assignments_by_shot.setdefault(assignment.shot_id, []).append(assignment)

    for shot_id, shot_assignments in sorted(assignments_by_shot.items()):
        shot_dicts: dict[int, dict[int, dict[str, dict]]] = {shot_id: {}}
        camdicts: dict[str, dict] = {}
        for assignment in shot_assignments:
            frame_data = aligned_result[assignment.shot_id][assignment.human_id][assignment.reference_fname]
            shot_dicts[shot_id].setdefault(assignment.human_id, {})[assignment.view_fname] = frame_data
            camdicts[assignment.view_fname] = multiview_cameras[assignment.view_name][assignment.view_fname]

        _, shot_alphas = render_smpl(camdicts, shot_dicts, smpl_model, device)
        alphas.update(shot_alphas)
    return alphas


def _visible_mask(data: dict, assignment: FrameAssignment, shape: tuple[int, int]) -> np.ndarray:
    mask = data["multiview_masks"][assignment.view_name][assignment.shot_id][assignment.view_person_id][assignment.view_fname]
    return _as_bool_mask(mask, shape)


def _alpha_mask(alpha: np.ndarray | None, shape: tuple[int, int], threshold: int) -> np.ndarray:
    if alpha is None:
        return np.zeros(shape, dtype=bool)
    if alpha.ndim == 3:
        alpha = alpha[..., 0]
    if alpha.shape != shape:
        alpha = cv2.resize(alpha.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return alpha > threshold


def _paint_overlay(image: np.ndarray, masks: list[tuple[np.ndarray, tuple[int, int, int]]], alpha: float = 0.52) -> np.ndarray:
    overlay = image.copy()
    for mask, color in masks:
        overlay[mask.astype(bool)] = color
    return cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0)


def _label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 520), 32), (0, 0, 0), thickness=-1)
    cv2.putText(out, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _comparison_image(
    image: np.ndarray,
    visible: np.ndarray,
    smpl: np.ndarray,
    support: np.ndarray,
    guard_pixels: int,
) -> np.ndarray:
    visible_guard = _morph(visible, "dilate", guard_pixels)
    overlap_before = visible & smpl
    overlap_after = visible & support
    missed_before = visible & ~smpl
    extra_before = smpl & ~visible_guard
    extra_after = support & ~visible_guard

    current = _paint_overlay(
        image,
        [
            (smpl, (0, 0, 255)),
            (visible, (0, 255, 0)),
            (overlap_before, (0, 255, 255)),
        ],
    )
    refined = _paint_overlay(
        image,
        [
            (support, (255, 255, 0)),
            (visible, (0, 255, 0)),
            (overlap_after, (255, 255, 255)),
        ],
    )
    errors = _paint_overlay(
        image,
        [
            (missed_before, (255, 0, 255)),
            (extra_before, (255, 0, 0)),
            (extra_after, (0, 0, 255)),
        ],
    )

    top = np.concatenate(
        [
            _label(image, "input image"),
            _label(current, "current SMPL: green=mask red=SMPL yellow=overlap"),
        ],
        axis=1,
    )
    bottom = np.concatenate(
        [
            _label(refined, "support mask: green=mask cyan=support white=covered"),
            _label(errors, "diagnostics: magenta=missed blue/red=outside guard"),
        ],
        axis=1,
    )
    return np.concatenate([top, bottom], axis=0)


def _blend_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    out = image.copy()
    color_layer = np.zeros_like(out)
    color_layer[:] = color
    mask_bool = mask.astype(bool)
    out[mask_bool] = cv2.addWeighted(out, 1.0 - alpha, color_layer, alpha, 0.0)[mask_bool]
    return out


def _draw_contours(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], thickness: int) -> np.ndarray:
    if not mask.any():
        return image
    contours, _ = cv2.findContours(_mask_to_uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, thickness, cv2.LINE_AA)
    return image


def _support_render_image(image: np.ndarray, visible: np.ndarray, smpl: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Single-frame overlay intended to be read like fitted_render_view_*.mp4."""
    support_delta = support & ~visible
    missed_by_smpl = visible & ~smpl
    out = image.copy()
    out = _blend_mask(out, smpl, (0, 128, 255), 0.34)
    out = _blend_mask(out, support_delta, (255, 255, 0), 0.46)
    out = _blend_mask(out, missed_by_smpl, (255, 0, 255), 0.42)
    out = _draw_contours(out, visible, (0, 255, 0), 3)
    out = _draw_contours(out, support, (255, 255, 0), 2)
    out = _draw_contours(out, smpl, (0, 128, 255), 1)

    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), thickness=-1)
    cv2.putText(
        out,
        "orange=current SMPL, green=visible mask, cyan=added support, magenta=visible missed by SMPL",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def _smpl_refinement_render_image(image: np.ndarray, visible: np.ndarray, before_smpl: np.ndarray, after_smpl: np.ndarray) -> np.ndarray:
    missed_after = visible & ~after_smpl
    out = image.copy()
    out = _blend_mask(out, before_smpl, (0, 128, 255), 0.28)
    out = _blend_mask(out, after_smpl, (255, 255, 0), 0.42)
    out = _blend_mask(out, missed_after, (255, 0, 255), 0.44)
    out = _draw_contours(out, visible, (0, 255, 0), 3)
    out = _draw_contours(out, before_smpl, (0, 128, 255), 2)
    out = _draw_contours(out, after_smpl, (255, 255, 0), 2)

    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), thickness=-1)
    cv2.putText(
        out,
        "orange=before SMPL, cyan=refined SMPL, green=visible mask, magenta=still missed",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def _write_video(frame_paths: list[Path], video_path: Path, fps: int) -> None:
    if not frame_paths:
        return
    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        return
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame_path in frame_paths:
        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        writer.write(frame)
    writer.release()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _to_torch_j2d(j2d: Any):
    import torch

    if j2d is None:
        return None
    if isinstance(j2d, torch.Tensor):
        tensor = j2d.detach().cpu().float()
    else:
        tensor = torch.as_tensor(j2d, dtype=torch.float32)
    if tensor.ndim != 2 or tensor.shape[1] < 2:
        return None
    return tensor[:, :2]


def _build_comotion_j2d_render_annotations(view_2d_detections: dict | None) -> dict:
    """Convert stored CoMotion j2d into the annotation format used by render_smpl_full."""
    if view_2d_detections is None:
        return {}

    import torch

    render_annotations: dict = {}
    for shot_id, shot_dict in view_2d_detections.items():
        render_annotations[shot_id] = {}
        for person_id, person_dict in shot_dict.items():
            render_annotations[shot_id][person_id] = {}
            for view_fname, frame_data in person_dict.items():
                j2d = _to_torch_j2d(frame_data.get("j2d"))
                if j2d is None:
                    continue
                num_joints = j2d.shape[0]
                valid = j2d.abs().sum(dim=1) > 1e-6
                body_with_conf = torch.cat([j2d, torch.ones(num_joints, 1)], dim=1)
                body_with_conf[~valid] = float("nan")
                render_annotations[shot_id][person_id][view_fname] = {
                    "bbox": frame_data.get("bbox"),
                    "body": body_with_conf,
                }
    return render_annotations


def _render_refined_mesh_overlays(
    refinement_dir: Path,
    data: dict,
    refined_result: dict,
    smpl_model,
    device,
    views: list[str] | None,
) -> list[str]:
    """Render the same mesh-overlay video style as fitted_render_<view>_comotion_j2d.mp4."""
    from types import SimpleNamespace

    from studiorecon.gaussian.rendering.renderer_wrapper import render_smpl_full

    requested_views = set(views) if views else None
    rendered_paths: list[str] = []
    cfg = SimpleNamespace(joint_threshold=0.3)
    for view_name in sorted(data["multiview_images"].keys()):
        if requested_views is not None and view_name not in requested_views:
            continue
        img_dict = data["multiview_images"].get(view_name, {})
        if not img_dict:
            print(f"[smpl-mask-refine] Skipping mesh render for {view_name} because no images were loaded.")
            continue

        view_comotion_j2d = _build_comotion_j2d_render_annotations(
            data["multiview_merged_results"].get(view_name)
        )
        video_name = f"refined_fitted_render_{view_name}_comotion_j2d"
        frame_dir = refinement_dir / video_name
        if frame_dir.exists():
            shutil.rmtree(frame_dir)
        frame_dir.mkdir(parents=True, exist_ok=True)
        output_video = refinement_dir / f"{video_name}.mp4"
        if output_video.exists():
            output_video.unlink()

        print(f"[smpl-mask-refine] Rendering refined mesh overlay for {view_name}: {output_video}")
        render_smpl_full(
            cfg,
            frame_dir,
            video_name,
            img_dict,
            data["colmap"],
            refined_result,
            smpl_model,
            device,
            view_2d_detections=view_comotion_j2d,
            skeleton_mode="op25",
        )
        rendered_paths.append(str(output_video))
    return rendered_paths


def _install_support_masks(refinement_dir: Path, humans_dir: Path, complete: bool, manifest: dict[str, Any]) -> None:
    if not complete:
        print("[smpl-mask-refine] Skipping support-mask install because this was a partial run.")
        return

    support_root = refinement_dir / "support_masks"
    for human_dir in sorted(support_root.glob("[0-9][0-9][0-9]")):
        target = humans_dir / human_dir.name / "support_masks"
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

        # Keep original masks as fallback for frames without a per-view association,
        # then overwrite with conservative support masks wherever refinement exists.
        original_dir = humans_dir / human_dir.name / "masks"
        if original_dir.exists():
            for mask_path in sorted(original_dir.glob("*")):
                if mask_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    shutil.copy2(mask_path, target / mask_path.name)
        for mask_path in sorted(human_dir.glob("*.png")):
            shutil.copy2(mask_path, target / mask_path.name)
        _write_json(target / "manifest.json", manifest | {"human": human_dir.name, "complete": True})
        print(f"[smpl-mask-refine] Installed support masks: {target}")


def _install_refined_smpl(refinement_dir: Path, humans_dir: Path, complete: bool, manifest: dict[str, Any]) -> None:
    if not complete:
        print("[smpl-mask-refine] Skipping refined-SMPL install because this was a partial run.")
        return

    refined_root = refinement_dir / "refined_smpl"
    if not refined_root.exists():
        print("[smpl-mask-refine] Skipping refined-SMPL install because no refined outputs were written.")
        return

    for human_dir in sorted(refined_root.glob("[0-9][0-9][0-9]")):
        target_dir = humans_dir / human_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)
        refined_optimized = human_dir / "optimized.pkl"
        if not refined_optimized.exists():
            continue
        shutil.copy2(refined_optimized, target_dir / "optimized_refined.pkl")
        _write_json(target_dir / "refined_smpl_manifest.json", manifest | {"human": human_dir.name, "complete": True})
        print(f"[smpl-mask-refine] Installed refined SMPL: {target_dir / 'optimized_refined.pkl'}")


def run(
    scene_work: Path,
    scene_output: Path,
    smpl_model_path: Path,
    gpu: int,
    views: list[str] | None,
    max_frames_per_view: int | None,
    frame_stride: int,
    smpl_alpha_threshold: int,
    smpl_dilation: int,
    smpl_guard_pixels: int,
    close_pixels: int,
    support_mode: str,
    guard_pixels: int,
    fps: int,
    install_support_masks: bool,
    install_refined_smpl: bool,
    refine_smpl: bool,
    refine_iters: int,
    refine_lr: float,
    refine_max_size: int,
    refine_guard_pixels: int,
    refine_max_trans: float,
    refine_max_scale_delta: float,
    refine_max_root_delta: float,
    refine_max_pose_delta: float,
    refine_fp_weight: float,
    refine_coverage_weight: float,
    refine_area_weight: float,
    refine_keypoint_weight: float,
    refine_bbox_weight: float,
    refine_prior_weight: float,
    refine_pose_prior_weight: float,
    refine_temporal_weight: float,
    refine_temporal_window: int,
    refine_keypoint_conf_threshold: float,
    refine_keypoint_huber_delta: float,
    refine_accept_fp_weight: float,
    refine_min_views: int,
    refine_accept_max_mean_joint_shift: float,
    refine_accept_max_joint_shift: float,
    refine_accept_max_pose_delta_norm: float,
    refine_accept_keypoint_error_tolerance_px: float,
    refine_accept_max_keypoint_error_px: float,
    refine_accept_max_outside_ratio: float,
    render_mesh_overlays: bool,
) -> dict[str, Any]:
    import torch

    from studiorecon.data.smpl_fitting_loader import prepare_data
    from studiorecon.human.smpl.smpl_wrapper import SMPLWrapper

    _require_cv2()
    data = prepare_data(scene_work, scene_output)
    aligned_result = data["aligned"]
    if aligned_result is None:
        raise FileNotFoundError(f"Aligned SMPL result not found under {scene_output / 'humans'}")

    selected_views = set(views) if views else None
    grouped = _collect_assignments(
        aligned_result=aligned_result,
        multiview_images=data["multiview_images"],
        multiview_cameras=data["multiview_cameras"],
        multiview_masks=data["multiview_masks"],
        selected_views=selected_views,
        frame_stride=frame_stride,
        max_frames_per_view=max_frames_per_view,
    )
    if not grouped:
        raise RuntimeError("No frames have aligned SMPL, images, cameras, and per-view human masks.")

    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    smpl_model = SMPLWrapper(_smpl_root(smpl_model_path), device=str(device)).to(device)
    smpl_model.eval()

    humans_dir = scene_output / "humans"
    refinement_dir = humans_dir / "smpl_mask_refinement"
    support_root = refinement_dir / "support_masks"
    combined_root = refinement_dir / "combined_support_masks"
    compare_root = refinement_dir / "compare_frames"
    render_root = refinement_dir / "support_render_frames"
    refined_render_root = refinement_dir / "refined_smpl_render_frames"
    for path in (support_root, combined_root, compare_root, render_root, refined_render_root):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    for video_path in refinement_dir.glob("compare_view_*.mp4"):
        video_path.unlink()
    for video_path in refinement_dir.glob("support_render_view_*.mp4"):
        video_path.unlink()
    for video_path in refinement_dir.glob("refined_smpl_render_view_*.mp4"):
        video_path.unlink()
    for video_path in refinement_dir.glob("refined_fitted_render_view_*_comotion_j2d.mp4"):
        video_path.unlink()

    refined_result = None
    refinement_infos: list[dict[str, Any]] = []
    refinement_config = MaskRefinementConfig(
        iters=refine_iters,
        lr=refine_lr,
        max_size=refine_max_size,
        guard_pixels=refine_guard_pixels,
        max_trans=refine_max_trans,
        max_scale_delta=refine_max_scale_delta,
        max_root_delta=refine_max_root_delta,
        max_pose_delta=refine_max_pose_delta,
        outside_weight=refine_fp_weight,
        contour_weight=refine_coverage_weight,
        area_weight=refine_area_weight,
        keypoint_weight=refine_keypoint_weight,
        bbox_weight=refine_bbox_weight,
        prior_weight=refine_prior_weight,
        pose_prior_weight=refine_pose_prior_weight,
        temporal_weight=refine_temporal_weight,
        temporal_window=refine_temporal_window,
        keypoint_conf_threshold=refine_keypoint_conf_threshold,
        keypoint_huber_delta=refine_keypoint_huber_delta,
        accept_fp_weight=refine_accept_fp_weight,
        accept_min_views=refine_min_views,
        accept_max_mean_joint_shift=refine_accept_max_mean_joint_shift,
        accept_max_joint_shift=refine_accept_max_joint_shift,
        accept_max_pose_delta_norm=refine_accept_max_pose_delta_norm,
        accept_keypoint_error_tolerance_px=refine_accept_keypoint_error_tolerance_px,
        accept_max_keypoint_error_px=refine_accept_max_keypoint_error_px,
        accept_max_outside_ratio=refine_accept_max_outside_ratio,
    )
    if refine_smpl:
        print("[smpl-mask-refine] Optimizing conservative bounded multi-view SMPL refinement")
        refined_result, refinement_infos = refine_aligned_smpl(
            aligned_result=aligned_result,
            data=data,
            grouped=grouped,
            smpl_model=smpl_model,
            device=device,
            config=refinement_config,
            smpl_alpha_threshold=smpl_alpha_threshold,
            hard_guard_pixels=guard_pixels,
        )
        _save_refined_smpl_outputs(refinement_dir, humans_dir, refined_result)

    refined_mesh_overlay_paths: list[str] = []
    if render_mesh_overlays:
        if refined_result is None:
            print("[smpl-mask-refine] Skipping refined mesh overlay render because --refine-smpl was not enabled.")
        else:
            refined_mesh_overlay_paths = _render_refined_mesh_overlays(
                refinement_dir=refinement_dir,
                data=data,
                refined_result=refined_result,
                smpl_model=smpl_model,
                device=device,
                views=views,
            )

    aggregate: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    records: list[dict[str, Any]] = []

    for (view_name, human_id), assignments in sorted(grouped.items()):
        print(f"[smpl-mask-refine] Rendering {view_name}, human {human_id:03d}, {len(assignments)} frames")
        alphas = _render_alphas_for_view_human(
            aligned_result=aligned_result,
            assignments=assignments,
            multiview_cameras=data["multiview_cameras"],
            smpl_model=smpl_model,
            device=device,
        )
        refined_alphas = {}
        if refined_result is not None:
            refined_alphas = _render_alphas_for_view_human(
                aligned_result=refined_result,
                assignments=assignments,
                multiview_cameras=data["multiview_cameras"],
                smpl_model=smpl_model,
                device=device,
            )

        human_support_dir = support_root / f"{human_id:03d}"
        human_support_dir.mkdir(parents=True, exist_ok=True)
        for assignment in assignments:
            image = data["multiview_images"][assignment.view_name][assignment.view_fname]
            shape = image.shape[:2]
            visible = _visible_mask(data, assignment, shape)
            alpha = alphas.get(assignment.view_fname)
            smpl = _alpha_mask(alpha, shape, smpl_alpha_threshold)
            refined_alpha = refined_alphas.get(assignment.view_fname)
            refined_smpl = _alpha_mask(refined_alpha, shape, smpl_alpha_threshold) if refined_alpha is not None else smpl
            support = _build_support_mask(
                visible,
                refined_smpl,
                smpl_dilation=smpl_dilation,
                smpl_guard_pixels=smpl_guard_pixels,
                close_pixels=close_pixels,
                support_mode=support_mode,
            )

            cv2.imwrite(str(human_support_dir / f"{assignment.view_fname}.png"), _mask_to_uint8(support))

            metric = _compute_metrics(visible, smpl, support, guard_pixels=guard_pixels)
            record = {
                "shot_id": assignment.shot_id,
                "human_id": human_id,
                "view": view_name,
                "frame": assignment.view_fname,
                "reference_frame": assignment.reference_fname,
                **metric,
            }
            if refined_result is not None:
                refined_metric = _compute_metrics(visible, smpl, refined_smpl, guard_pixels=guard_pixels)
                record.update(
                    {
                        "refined_visible_recall_before": refined_metric["visible_recall_before"],
                        "refined_visible_recall_after": refined_metric["visible_recall_after"],
                        "refined_visible_iou_before": refined_metric["visible_iou_before"],
                        "refined_visible_iou_after": refined_metric["visible_iou_after"],
                        "refined_missed_visible_pixels_before": refined_metric["missed_visible_pixels_before"],
                        "refined_missed_visible_pixels_after": refined_metric["missed_visible_pixels_after"],
                        "refined_outside_visible_guard_pixels_before": refined_metric["outside_visible_guard_pixels_before"],
                        "refined_outside_visible_guard_pixels_after": refined_metric["outside_visible_guard_pixels_after"],
                        "refined_smpl_to_visible_area": refined_metric["support_to_visible_area"],
                    }
                )
            records.append(record)

            frame_aggregate = aggregate.setdefault(view_name, {}).setdefault(
                assignment.view_fname,
                {
                    "image": image,
                    "visible": np.zeros(shape, dtype=bool),
                    "smpl": np.zeros(shape, dtype=bool),
                    "refined_smpl": np.zeros(shape, dtype=bool),
                    "support": np.zeros(shape, dtype=bool),
                },
            )
            frame_aggregate["visible"] |= visible
            frame_aggregate["smpl"] |= smpl
            frame_aggregate["refined_smpl"] |= refined_smpl
            frame_aggregate["support"] |= support

    for view_name, frame_dict in sorted(aggregate.items()):
        view_compare_dir = compare_root / view_name
        view_compare_dir.mkdir(parents=True, exist_ok=True)
        view_render_dir = render_root / view_name
        view_render_dir.mkdir(parents=True, exist_ok=True)
        view_refined_render_dir = refined_render_root / view_name
        view_refined_render_dir.mkdir(parents=True, exist_ok=True)
        view_combined_dir = combined_root / view_name
        view_combined_dir.mkdir(parents=True, exist_ok=True)
        compare_frame_paths: list[Path] = []
        render_frame_paths: list[Path] = []
        refined_render_frame_paths: list[Path] = []
        for idx, (frame_name, frame_data) in enumerate(sorted(frame_dict.items())):
            combined_mask = frame_data["support"]
            cv2.imwrite(str(view_combined_dir / f"{frame_name}.png"), _mask_to_uint8(combined_mask))
            comparison = _comparison_image(
                frame_data["image"],
                frame_data["visible"],
                frame_data["smpl"],
                frame_data["support"],
                guard_pixels=guard_pixels,
            )
            frame_path = view_compare_dir / f"{idx:05d}_{frame_name}.jpg"
            cv2.imwrite(str(frame_path), comparison)
            compare_frame_paths.append(frame_path)

            render = _support_render_image(
                frame_data["image"],
                frame_data["visible"],
                frame_data["smpl"],
                frame_data["support"],
            )
            render_path = view_render_dir / f"{idx:05d}_{frame_name}.jpg"
            cv2.imwrite(str(render_path), render)
            render_frame_paths.append(render_path)

            if refined_result is not None:
                refined_render = _smpl_refinement_render_image(
                    frame_data["image"],
                    frame_data["visible"],
                    frame_data["smpl"],
                    frame_data["refined_smpl"],
                )
                refined_render_path = view_refined_render_dir / f"{idx:05d}_{frame_name}.jpg"
                cv2.imwrite(str(refined_render_path), refined_render)
                refined_render_frame_paths.append(refined_render_path)

        _write_video(compare_frame_paths, refinement_dir / f"compare_{view_name}.mp4", fps=fps)
        _write_video(render_frame_paths, refinement_dir / f"support_render_{view_name}.mp4", fps=fps)
        if refined_render_frame_paths:
            _write_video(refined_render_frame_paths, refinement_dir / f"refined_smpl_render_{view_name}.mp4", fps=fps)

    per_view: dict[str, dict[str, float | int]] = {}
    for view_name in sorted({str(r["view"]) for r in records}):
        per_view[view_name] = _aggregate_metrics([r for r in records if r["view"] == view_name])
    per_human: dict[str, dict[str, float | int]] = {}
    for human_id in sorted({int(r["human_id"]) for r in records}):
        per_human[f"{human_id:03d}"] = _aggregate_metrics([r for r in records if int(r["human_id"]) == human_id])

    complete = max_frames_per_view is None and frame_stride == 1 and selected_views is None
    manifest = {
        "stage": "smpl_mask_refinement",
        "scene_work": str(scene_work),
        "scene_output": str(scene_output),
        "smpl_model": str(smpl_model_path),
        "views": sorted(selected_views) if selected_views else "all",
        "max_frames_per_view": max_frames_per_view,
        "frame_stride": frame_stride,
        "smpl_alpha_threshold": smpl_alpha_threshold,
        "smpl_dilation": smpl_dilation,
        "smpl_guard_pixels": smpl_guard_pixels,
        "close_pixels": close_pixels,
        "support_mode": support_mode,
        "guard_pixels": guard_pixels,
        "complete": complete,
        "total_records": len(records),
        "aggregate": _aggregate_metrics(records),
        "actual_smpl_refinement": {
            "enabled": refine_smpl,
            "algorithm": "bounded_multiview_smpl_refinement",
            "config": refinement_config.to_dict(),
            "metrics": _aggregate_refined_smpl_metrics(records),
            "optimization_records": refinement_infos,
            "refined_aligned_result": str(refinement_dir / "refined_aligned_result.pkl") if refine_smpl else None,
            "refined_optimized_root": str(refinement_dir / "refined_smpl") if refine_smpl else None,
            "mesh_overlay_videos": refined_mesh_overlay_paths,
        },
        "per_view": per_view,
        "per_human": per_human,
        "records": records,
    }
    _write_json(refinement_dir / "summary.json", manifest)

    if install_support_masks:
        _install_support_masks(refinement_dir, humans_dir, complete=complete, manifest=manifest)
    if install_refined_smpl:
        _install_refined_smpl(refinement_dir, humans_dir, complete=complete and refine_smpl, manifest=manifest)

    print(f"[smpl-mask-refine] Wrote summary: {refinement_dir / 'summary.json'}")
    print(f"[smpl-mask-refine] Wrote comparison videos: {refinement_dir / 'compare_<view>.mp4'}")
    print(f"[smpl-mask-refine] Wrote overlay videos: {refinement_dir / 'support_render_<view>.mp4'}")
    if refine_smpl:
        print(f"[smpl-mask-refine] Wrote refined SMPL overlay videos: {refinement_dir / 'refined_smpl_render_<view>.mp4'}")
    if refined_mesh_overlay_paths:
        print("[smpl-mask-refine] Wrote refined mesh overlay videos:")
        for path in refined_mesh_overlay_paths:
            print(f"  {path}")
    return manifest


def _parse_views(raw: str | None) -> list[str] | None:
    if raw is None or raw.strip() == "":
        return None
    views: list[str] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if item.isdigit():
            views.append(f"view_{item}")
        else:
            views.append(item)
    return views


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-work", type=Path, required=True)
    parser.add_argument("--scene-output", type=Path, required=True)
    parser.add_argument("--smpl-model", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--views", default=None, help="Comma-separated views, e.g. view_0,view_1 or 0,1. Defaults to all.")
    parser.add_argument("--max-frames-per-view", type=int, default=None, help="Limit frames per view for quick validation.")
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--smpl-alpha-threshold", type=int, default=8)
    parser.add_argument("--smpl-dilation", type=int, default=3)
    parser.add_argument("--smpl-guard-pixels", type=int, default=14)
    parser.add_argument("--close-pixels", type=int, default=3)
    parser.add_argument(
        "--support-mode",
        choices=("visible-guarded-smpl", "visible-smpl-union", "visible"),
        default="visible-guarded-smpl",
    )
    parser.add_argument("--guard-pixels", type=int, default=10)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument(
        "--install-support-masks",
        action="store_true",
        help="Install complete support masks into humans/<id>/support_masks for Gaussian training.",
    )
    parser.add_argument(
        "--install-refined-smpl",
        action="store_true",
        help="Install complete refined optimized.pkl files as humans/<id>/optimized_refined.pkl for Gaussian training.",
    )
    parser.add_argument(
        "--refine-smpl",
        action="store_true",
        help="Run bounded multi-view SMPL refinement before rendering/support masks.",
    )
    parser.add_argument("--refine-iters", type=int, default=40)
    parser.add_argument("--refine-lr", type=float, default=0.03)
    parser.add_argument("--refine-max-size", type=int, default=256)
    parser.add_argument("--refine-guard-pixels", type=int, default=18)
    parser.add_argument("--refine-max-trans", type=float, default=0.08)
    parser.add_argument("--refine-max-scale-delta", type=float, default=0.0)
    parser.add_argument("--refine-max-root-delta", type=float, default=0.08)
    parser.add_argument("--refine-max-pose-delta", type=float, default=0.08)
    parser.add_argument("--refine-fp-weight", type=float, default=1.5)
    parser.add_argument("--refine-coverage-weight", type=float, default=1.0)
    parser.add_argument("--refine-area-weight", type=float, default=0.25)
    parser.add_argument("--refine-keypoint-weight", type=float, default=4.0)
    parser.add_argument("--refine-bbox-weight", type=float, default=0.05)
    parser.add_argument("--refine-prior-weight", type=float, default=0.15)
    parser.add_argument("--refine-pose-prior-weight", type=float, default=0.75)
    parser.add_argument("--refine-temporal-weight", type=float, default=0.10)
    parser.add_argument("--refine-temporal-window", type=int, default=2)
    parser.add_argument("--refine-keypoint-conf-threshold", type=float, default=0.30)
    parser.add_argument("--refine-keypoint-huber-delta", type=float, default=0.03)
    parser.add_argument("--refine-accept-fp-weight", type=float, default=3.0)
    parser.add_argument("--refine-min-views", type=int, default=2)
    parser.add_argument("--refine-accept-max-mean-joint-shift", type=float, default=8.0)
    parser.add_argument("--refine-accept-max-joint-shift", type=float, default=30.0)
    parser.add_argument("--refine-accept-max-pose-delta-norm", type=float, default=0.45)
    parser.add_argument("--refine-accept-keypoint-error-tolerance-px", type=float, default=2.0)
    parser.add_argument("--refine-accept-max-keypoint-error-px", type=float, default=35.0)
    parser.add_argument("--refine-accept-max-outside-ratio", type=float, default=0.08)
    parser.add_argument(
        "--render-mesh-overlays",
        action="store_true",
        help="Render refined_fitted_render_<view>_comotion_j2d.mp4 using the same mesh overlay style as final SMPL fitting.",
    )
    args = parser.parse_args(argv)

    run(
        scene_work=args.scene_work,
        scene_output=args.scene_output,
        smpl_model_path=args.smpl_model,
        gpu=args.gpu,
        views=_parse_views(args.views),
        max_frames_per_view=args.max_frames_per_view,
        frame_stride=max(args.frame_stride, 1),
        smpl_alpha_threshold=args.smpl_alpha_threshold,
        smpl_dilation=max(args.smpl_dilation, 0),
        smpl_guard_pixels=max(args.smpl_guard_pixels, 0),
        close_pixels=max(args.close_pixels, 0),
        support_mode=args.support_mode,
        guard_pixels=max(args.guard_pixels, 0),
        fps=max(args.fps, 1),
        install_support_masks=args.install_support_masks,
        install_refined_smpl=args.install_refined_smpl,
        refine_smpl=args.refine_smpl,
        refine_iters=max(args.refine_iters, 0),
        refine_lr=args.refine_lr,
        refine_max_size=max(args.refine_max_size, 1),
        refine_guard_pixels=max(args.refine_guard_pixels, 0),
        refine_max_trans=max(args.refine_max_trans, 0.0),
        refine_max_scale_delta=max(args.refine_max_scale_delta, 0.0),
        refine_max_root_delta=max(args.refine_max_root_delta, 0.0),
        refine_max_pose_delta=max(args.refine_max_pose_delta, 0.0),
        refine_fp_weight=args.refine_fp_weight,
        refine_coverage_weight=args.refine_coverage_weight,
        refine_area_weight=args.refine_area_weight,
        refine_keypoint_weight=args.refine_keypoint_weight,
        refine_bbox_weight=args.refine_bbox_weight,
        refine_prior_weight=args.refine_prior_weight,
        refine_pose_prior_weight=args.refine_pose_prior_weight,
        refine_temporal_weight=args.refine_temporal_weight,
        refine_temporal_window=max(args.refine_temporal_window, 0),
        refine_keypoint_conf_threshold=args.refine_keypoint_conf_threshold,
        refine_keypoint_huber_delta=args.refine_keypoint_huber_delta,
        refine_accept_fp_weight=args.refine_accept_fp_weight,
        refine_min_views=max(args.refine_min_views, 1),
        refine_accept_max_mean_joint_shift=max(args.refine_accept_max_mean_joint_shift, 0.0),
        refine_accept_max_joint_shift=max(args.refine_accept_max_joint_shift, 0.0),
        refine_accept_max_pose_delta_norm=max(args.refine_accept_max_pose_delta_norm, 0.0),
        refine_accept_keypoint_error_tolerance_px=max(args.refine_accept_keypoint_error_tolerance_px, 0.0),
        refine_accept_max_keypoint_error_px=max(args.refine_accept_max_keypoint_error_px, 0.0),
        refine_accept_max_outside_ratio=max(args.refine_accept_max_outside_ratio, 0.0),
        render_mesh_overlays=args.render_mesh_overlays,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
