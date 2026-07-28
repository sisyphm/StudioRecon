"""Compare hard-rendered SMPL meshes against per-person human masks."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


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
    reference_frame: str
    view_name: str
    view_frame: str
    view_person_id: int


def _smpl_root(path: Path) -> Path:
    return path.parent if path.is_file() else path


def _frame_index(frame_name: str) -> str:
    return frame_name.split("_")[-1]


def _parse_views(raw: str | None) -> list[str] | None:
    if raw is None or raw.strip() == "":
        return None
    views = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        views.append(f"view_{item}" if item.isdigit() else item)
    return views


def _load_pickle(path: Path) -> Any:
    with open(path, "rb") as file:
        return pickle.load(file)


def _to_bool_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.zeros(shape, dtype=bool)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape != shape:
        mask = cv2.resize(mask.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > 0.5


def _alpha_to_mask(alpha: np.ndarray | None, shape: tuple[int, int], threshold: int) -> np.ndarray:
    if alpha is None:
        return np.zeros(shape, dtype=bool)
    if alpha.ndim == 3:
        alpha = alpha[..., 0]
    if alpha.shape != shape:
        alpha = cv2.resize(alpha.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return alpha > threshold


def _mask_to_u8(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.uint8) * 255)


def _dilate(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return mask.astype(bool)
    kernel = np.ones((2 * pixels + 1, 2 * pixels + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1) > 0


def _draw_contours(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], thickness: int) -> np.ndarray:
    if not mask.any():
        return image
    contours, _ = cv2.findContours(_mask_to_u8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, thickness, cv2.LINE_AA)
    return image


def _blend_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    if not mask.any():
        return image
    out = image.copy()
    color_image = np.zeros_like(out)
    color_image[:] = color
    blended = cv2.addWeighted(out, 1.0 - alpha, color_image, alpha, 0.0)
    out[mask] = blended[mask]
    return out


def _label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), (0, 0, 0), thickness=-1)
    cv2.putText(out, text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _resize_like(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if image.shape[:2] == shape:
        return image
    return cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def _mesh_overlay(image: np.ndarray, render_rgb: np.ndarray | None, alpha: np.ndarray | None) -> np.ndarray:
    if render_rgb is None or alpha is None:
        return image.copy()
    render_rgb = _resize_like(render_rgb, image.shape[:2])
    alpha = _resize_like(alpha, image.shape[:2]).astype(np.float32) / 255.0
    if alpha.ndim == 2:
        alpha = alpha[..., None]
    alpha = np.clip(alpha * 0.80, 0.0, 1.0)
    return (image.astype(np.float32) * (1.0 - alpha) + render_rgb.astype(np.float32) * alpha).astype(np.uint8)


def _metric_record(
    visible: np.ndarray,
    smpl: np.ndarray,
    guard_pixels: int,
    outside_weight: float,
) -> dict[str, float | int]:
    guard = _dilate(visible, guard_pixels)
    visible_pixels = int(visible.sum())
    smpl_pixels = int(smpl.sum())
    overlap = int((visible & smpl).sum())
    missed = int((visible & ~smpl).sum())
    outside = int((smpl & ~guard).sum())
    union = int((visible | smpl).sum())
    return {
        "visible_pixels": visible_pixels,
        "smpl_pixels": smpl_pixels,
        "overlap_pixels": overlap,
        "missed_visible_pixels": missed,
        "outside_guard_pixels": outside,
        "visible_recall": float(overlap / visible_pixels) if visible_pixels else 0.0,
        "visible_iou": float(overlap / union) if union else 0.0,
        "outside_ratio": float(outside / smpl_pixels) if smpl_pixels else 0.0,
        "area_ratio": float(smpl_pixels / visible_pixels) if visible_pixels else 0.0,
        "score": float(missed) + outside_weight * float(outside),
    }


def _comparison_panel(
    image: np.ndarray,
    visible: np.ndarray,
    smpl: np.ndarray,
    render_rgb: np.ndarray | None,
    alpha: np.ndarray | None,
    guard_pixels: int,
    title: str,
    metrics: dict[str, float | int],
) -> np.ndarray:
    guard = _dilate(visible, guard_pixels)
    missed = visible & ~smpl
    outside = smpl & ~guard

    out = _mesh_overlay(image, render_rgb, alpha)
    out = _blend_mask(out, visible, (0, 180, 0), 0.18)
    out = _blend_mask(out, missed, (255, 0, 255), 0.50)
    out = _blend_mask(out, outside, (0, 0, 255), 0.55)
    out = _draw_contours(out, visible, (0, 255, 0), 3)
    out = _draw_contours(out, smpl, (0, 180, 255), 2)

    text = (
        f"{title} | recall {metrics['visible_recall']:.3f} "
        f"iou {metrics['visible_iou']:.3f} outside {metrics['outside_ratio']:.3f} "
        f"area {metrics['area_ratio']:.3f}"
    )
    return _label(out, text)


def _error_panel(
    image: np.ndarray,
    visible: np.ndarray,
    smpl: np.ndarray,
    guard_pixels: int,
    title: str,
) -> np.ndarray:
    guard = _dilate(visible, guard_pixels)
    overlap = visible & smpl
    missed = visible & ~smpl
    outside = smpl & ~guard
    inside_extra = smpl & guard & ~visible

    out = image.copy()
    out = _blend_mask(out, overlap, (255, 255, 255), 0.40)
    out = _blend_mask(out, inside_extra, (255, 255, 0), 0.42)
    out = _blend_mask(out, missed, (255, 0, 255), 0.55)
    out = _blend_mask(out, outside, (0, 0, 255), 0.60)
    out = _draw_contours(out, visible, (0, 255, 0), 3)
    out = _draw_contours(out, smpl, (0, 180, 255), 2)
    return _label(out, title)


def _make_frame(
    image: np.ndarray,
    visible: np.ndarray,
    before_smpl: np.ndarray,
    before_rgb: np.ndarray | None,
    before_alpha: np.ndarray | None,
    before_metrics: dict[str, float | int],
    guard_pixels: int,
    after_smpl: np.ndarray | None = None,
    after_rgb: np.ndarray | None = None,
    after_alpha: np.ndarray | None = None,
    after_metrics: dict[str, float | int] | None = None,
) -> np.ndarray:
    if after_smpl is None or after_metrics is None:
        mask_panel = _label(_draw_contours(_blend_mask(image.copy(), visible, (0, 180, 0), 0.22), visible, (0, 255, 0), 3), "human region")
        mesh_panel = _comparison_panel(image, visible, before_smpl, before_rgb, before_alpha, guard_pixels, "SMPL mesh vs human", before_metrics)
        error_panel = _error_panel(
            image,
            visible,
            before_smpl,
            guard_pixels,
            "white=overlap cyan=inside-extra magenta=missed red=outside",
        )
        blank = _label(image.copy(), "green contour=human mask, orange contour=SMPL silhouette")
        return np.concatenate([np.concatenate([mask_panel, mesh_panel], axis=1), np.concatenate([error_panel, blank], axis=1)], axis=0)

    before_panel = _comparison_panel(image, visible, before_smpl, before_rgb, before_alpha, guard_pixels, "before", before_metrics)
    after_panel = _comparison_panel(image, visible, after_smpl, after_rgb, after_alpha, guard_pixels, "after", after_metrics)
    before_error = _error_panel(image, visible, before_smpl, guard_pixels, "before errors")
    after_error = _error_panel(image, visible, after_smpl, guard_pixels, "after errors")
    return np.concatenate([np.concatenate([before_panel, after_panel], axis=1), np.concatenate([before_error, after_error], axis=1)], axis=0)


def _collect_assignments(
    aligned_result: dict,
    data: dict,
    selected_views: set[str] | None,
    frame_stride: int,
    max_frames_per_view: int | None,
) -> list[FrameAssignment]:
    assignments = []
    frames_by_view: dict[str, set[str]] = {}
    for shot_id, shot_dict in sorted(aligned_result.items()):
        for human_id, person_dict in sorted(shot_dict.items()):
            for reference_frame, frame_data in sorted(person_dict.items()):
                view_person_map = frame_data.get("view_person_map", {})
                frame_idx = _frame_index(reference_frame)
                for view_name, view_person_id in sorted(view_person_map.items()):
                    if selected_views is not None and view_name not in selected_views:
                        continue
                    view_frame = f"{view_name}_{frame_idx}"
                    if view_frame not in data["multiview_images"].get(view_name, {}):
                        continue
                    if view_frame not in data["multiview_cameras"].get(view_name, {}):
                        continue
                    if view_frame not in data["multiview_masks"].get(view_name, {}).get(shot_id, {}).get(view_person_id, {}):
                        continue
                    frames_by_view.setdefault(view_name, set()).add(view_frame)
                    assignments.append(
                        FrameAssignment(
                            shot_id=int(shot_id),
                            human_id=int(human_id),
                            reference_frame=reference_frame,
                            view_name=view_name,
                            view_frame=view_frame,
                            view_person_id=int(view_person_id),
                        )
                    )

    selected_frames: dict[str, set[str]] = {}
    for view_name, frame_names in frames_by_view.items():
        names = sorted(frame_names)
        if frame_stride > 1:
            names = names[::frame_stride]
        if max_frames_per_view is not None:
            names = names[:max_frames_per_view]
        selected_frames[view_name] = set(names)

    return [a for a in assignments if a.view_frame in selected_frames.get(a.view_name, set())]


def _render_view_human(
    result: dict,
    assignments: list[FrameAssignment],
    data: dict,
    smpl_model,
    device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    from studiorecon.gaussian.rendering.smpl_renderer import render_smpl

    if not assignments:
        return {}, {}
    shot_dicts: dict[int, dict[int, dict[str, dict]]] = {}
    camdicts: dict[str, dict] = {}
    for assignment in assignments:
        frame_data = result[assignment.shot_id][assignment.human_id][assignment.reference_frame]
        shot_dicts.setdefault(assignment.shot_id, {}).setdefault(assignment.human_id, {})[assignment.view_frame] = frame_data
        camdicts[assignment.view_frame] = data["multiview_cameras"][assignment.view_name][assignment.view_frame]
    return render_smpl(camdicts, shot_dicts, smpl_model, device)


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


def _aggregate(records: list[dict[str, Any]]) -> dict[str, float | int]:
    if not records:
        return {"frames": 0}
    sums = {
        "visible_pixels": sum(int(r["visible_pixels"]) for r in records),
        "smpl_pixels": sum(int(r["smpl_pixels"]) for r in records),
        "overlap_pixels": sum(int(r["overlap_pixels"]) for r in records),
        "missed_visible_pixels": sum(int(r["missed_visible_pixels"]) for r in records),
        "outside_guard_pixels": sum(int(r["outside_guard_pixels"]) for r in records),
        "score": sum(float(r["score"]) for r in records),
    }
    visible = sums["visible_pixels"]
    smpl = sums["smpl_pixels"]
    overlap = sums["overlap_pixels"]
    union = visible + smpl - overlap
    return {
        "frames": len(records),
        **sums,
        "visible_recall": float(overlap / visible) if visible else 0.0,
        "visible_iou": float(overlap / union) if union else 0.0,
        "outside_ratio": float(sums["outside_guard_pixels"] / smpl) if smpl else 0.0,
        "area_ratio": float(smpl / visible) if visible else 0.0,
    }


def run(
    scene_work: Path,
    scene_output: Path,
    smpl_model_path: Path,
    gpu: int,
    views: list[str] | None,
    max_frames_per_view: int | None,
    frame_stride: int,
    smpl_alpha_threshold: int,
    guard_pixels: int,
    outside_weight: float,
    fps: int,
    candidate_result: Path | None,
    output_dir: Path | None,
) -> dict[str, Any]:
    import torch

    from studiorecon.data.smpl_fitting_loader import prepare_data
    from studiorecon.human.smpl.smpl_wrapper import SMPLWrapper

    _require_cv2()
    data = prepare_data(scene_work, scene_output)
    aligned_result = data["aligned"]
    if aligned_result is None:
        raise FileNotFoundError(f"Missing aligned SMPL result under {scene_output / 'humans'}")

    candidate = _load_pickle(candidate_result) if candidate_result is not None else None
    selected_views = set(views) if views else None
    assignments = _collect_assignments(
        aligned_result=aligned_result,
        data=data,
        selected_views=selected_views,
        frame_stride=frame_stride,
        max_frames_per_view=max_frames_per_view,
    )
    if not assignments:
        raise RuntimeError("No comparable frames with SMPL, images, cameras, and per-person masks were found.")

    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    smpl_model = SMPLWrapper(_smpl_root(smpl_model_path), device=str(device)).to(device)
    smpl_model.eval()

    root = output_dir or (scene_output / "humans" / "smpl_mask_comparison")
    if root.exists():
        shutil.rmtree(root)
    frames_root = root / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int], list[FrameAssignment]] = {}
    for assignment in assignments:
        grouped.setdefault((assignment.view_name, assignment.human_id), []).append(assignment)

    frame_paths_by_view: dict[str, list[Path]] = {}
    for (view_name, human_id), group in sorted(grouped.items()):
        print(f"[smpl-mask-compare] Rendering {view_name}, human {human_id:03d}, {len(group)} frames")
        before_rgb, before_alpha = _render_view_human(aligned_result, group, data, smpl_model, device)
        after_rgb, after_alpha = ({}, {})
        if candidate is not None:
            after_rgb, after_alpha = _render_view_human(candidate, group, data, smpl_model, device)

        view_dir = frames_root / view_name
        view_dir.mkdir(parents=True, exist_ok=True)
        frame_paths = frame_paths_by_view.setdefault(view_name, [])
        for assignment in sorted(group, key=lambda item: (item.view_frame, item.human_id)):
            image = data["multiview_images"][assignment.view_name][assignment.view_frame]
            shape = image.shape[:2]
            visible = _to_bool_mask(
                data["multiview_masks"][assignment.view_name][assignment.shot_id][assignment.view_person_id][assignment.view_frame],
                shape,
            )
            before_smpl = _alpha_to_mask(before_alpha.get(assignment.view_frame), shape, smpl_alpha_threshold)
            before_metrics = _metric_record(visible, before_smpl, guard_pixels, outside_weight)
            after_smpl = None
            after_metrics = None
            if candidate is not None:
                after_smpl = _alpha_to_mask(after_alpha.get(assignment.view_frame), shape, smpl_alpha_threshold)
                after_metrics = _metric_record(visible, after_smpl, guard_pixels, outside_weight)

            frame = _make_frame(
                image=image,
                visible=visible,
                before_smpl=before_smpl,
                before_rgb=before_rgb.get(assignment.view_frame),
                before_alpha=before_alpha.get(assignment.view_frame),
                before_metrics=before_metrics,
                guard_pixels=guard_pixels,
                after_smpl=after_smpl,
                after_rgb=after_rgb.get(assignment.view_frame),
                after_alpha=after_alpha.get(assignment.view_frame),
                after_metrics=after_metrics,
            )
            frame_path = view_dir / f"{assignment.view_frame}_human_{human_id:03d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            frame_paths.append(frame_path)

            record = {
                "shot_id": assignment.shot_id,
                "human_id": human_id,
                "view": view_name,
                "frame": assignment.view_frame,
                "reference_frame": assignment.reference_frame,
                **before_metrics,
            }
            if after_metrics is not None:
                record["candidate"] = after_metrics
                record["delta"] = {
                    "score": float(after_metrics["score"]) - float(before_metrics["score"]),
                    "missed_visible_pixels": int(after_metrics["missed_visible_pixels"]) - int(before_metrics["missed_visible_pixels"]),
                    "outside_guard_pixels": int(after_metrics["outside_guard_pixels"]) - int(before_metrics["outside_guard_pixels"]),
                    "visible_recall": float(after_metrics["visible_recall"]) - float(before_metrics["visible_recall"]),
                    "visible_iou": float(after_metrics["visible_iou"]) - float(before_metrics["visible_iou"]),
                }
            records.append(record)

    videos: dict[str, str] = {}
    for view_name, frame_paths in sorted(frame_paths_by_view.items()):
        frame_paths = sorted(frame_paths)
        video_path = root / f"smpl_vs_human_region_{view_name}.mp4"
        _write_video(frame_paths, video_path, fps)
        videos[view_name] = str(video_path)

    per_view = {view: _aggregate([r for r in records if r["view"] == view]) for view in sorted({r["view"] for r in records})}
    per_human = {
        f"{human_id:03d}": _aggregate([r for r in records if int(r["human_id"]) == human_id])
        for human_id in sorted({int(r["human_id"]) for r in records})
    }
    summary = {
        "scene_work": str(scene_work),
        "scene_output": str(scene_output),
        "candidate_result": str(candidate_result) if candidate_result is not None else None,
        "views": sorted(selected_views) if selected_views else "all",
        "max_frames_per_view": max_frames_per_view,
        "frame_stride": frame_stride,
        "smpl_alpha_threshold": smpl_alpha_threshold,
        "guard_pixels": guard_pixels,
        "outside_weight": outside_weight,
        "total_records": len(records),
        "aggregate": _aggregate(records),
        "per_view": per_view,
        "per_human": per_human,
        "videos": videos,
        "records": records,
    }
    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[smpl-mask-compare] Wrote summary: {summary_path}")
    for path in videos.values():
        print(f"[smpl-mask-compare] Wrote video: {path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-work", type=Path, required=True)
    parser.add_argument("--scene-output", type=Path, required=True)
    parser.add_argument("--smpl-model", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--views", default=None, help="Comma-separated views, e.g. view_0,view_1 or 0,1. Defaults to all.")
    parser.add_argument("--max-frames-per-view", type=int, default=None)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--smpl-alpha-threshold", type=int, default=8)
    parser.add_argument("--guard-pixels", type=int, default=10)
    parser.add_argument("--outside-weight", type=float, default=3.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--candidate-result", type=Path, default=None, help="Optional refined_aligned_result.pkl for before/after comparison.")
    parser.add_argument("--output-dir", type=Path, default=None)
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
        guard_pixels=max(args.guard_pixels, 0),
        outside_weight=args.outside_weight,
        fps=max(args.fps, 1),
        candidate_result=args.candidate_result,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
