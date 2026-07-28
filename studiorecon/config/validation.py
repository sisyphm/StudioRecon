"""Config and scene-layout validation."""

from __future__ import annotations

from pathlib import Path

from studiorecon.config.paths import ResolvedPaths
from studiorecon.config.schema import StudioReconConfig


def validate_config(config: StudioReconConfig) -> None:
    if not config.scene.name:
        raise ValueError("scene.name must be non-empty")
    if config.scene.num_humans < 1:
        raise ValueError("scene.num_humans must be >= 1")
    if not config.scene.train_views:
        raise ValueError("scene.train_views must contain at least one view")
    overlap = set(config.scene.train_views) & set(config.scene.eval_views)
    if overlap:
        raise ValueError(f"scene.eval_views overlaps train_views: {sorted(overlap)}")
    if config.scene.reference_view != "auto" and not config.scene.reference_view.startswith("view_"):
        raise ValueError("scene.reference_view must be 'auto' or use the form 'view_<index>'")
    if config.scene.init_frame != "auto" and int(config.scene.init_frame) < 0:
        raise ValueError("scene.init_frame must be 'auto' or a non-negative frame index")
    if config.training.background_iterations < 1:
        raise ValueError("training.background_iterations must be positive")
    if config.training.human_iterations < 1:
        raise ValueError("training.human_iterations must be positive")


def validate_input_scene(paths: ResolvedPaths, train_views: list[int], eval_views: list[int] | None = None) -> list[str]:
    """Return missing required input paths without raising."""
    missing: list[str] = []
    for view_idx in [*train_views, *(eval_views or [])]:
        view_dir = paths.video_dir / f"view_{view_idx}"
        if not view_dir.exists():
            missing.append(str(view_dir))
    return missing


def ensure_work_dirs(paths: ResolvedPaths) -> None:
    for path in [
        paths.scene_work,
        paths.scene_output,
        paths.checkpoints_dir,
    ]:
        Path(path).mkdir(parents=True, exist_ok=True)
