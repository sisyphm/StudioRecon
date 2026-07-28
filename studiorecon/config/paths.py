"""Resolved filesystem layout for a StudioRecon scene."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from studiorecon.config.schema import StudioReconConfig


@dataclass(frozen=True, slots=True)
class ResolvedPaths:
    repo_root: Path
    data_root: Path
    work_root: Path
    output_root: Path
    third_party_root: Path
    checkpoint_root: Path
    scene_data: Path
    scene_work: Path
    scene_output: Path
    video_dir: Path
    composite_dir: Path
    masks_dir: Path
    gen3c_dir: Path
    pose_dir: Path
    smpl_fitting_dir: Path
    checkpoints_dir: Path


def _resolve(root: Path, value: Path) -> Path:
    value = Path(value).expanduser()
    return value if value.is_absolute() else root / value


def resolve_paths(config: StudioReconConfig, repo_root: str | Path | None = None) -> ResolvedPaths:
    root = Path(repo_root).resolve() if repo_root else Path.cwd().resolve()
    scene_name = config.scene.name

    data_root = _resolve(root, config.paths.data_root)
    work_root = _resolve(root, config.paths.work_root)
    output_root = _resolve(root, config.paths.output_root)
    third_party_root = _resolve(root, config.paths.third_party_root)
    checkpoint_root = _resolve(root, config.paths.checkpoint_root)

    scene_data = data_root / scene_name
    scene_work = work_root / scene_name
    scene_output = output_root / scene_name

    return ResolvedPaths(
        repo_root=root,
        data_root=data_root,
        work_root=work_root,
        output_root=output_root,
        third_party_root=third_party_root,
        checkpoint_root=checkpoint_root,
        scene_data=scene_data,
        scene_work=scene_work,
        scene_output=scene_output,
        video_dir=scene_data / "video",
        composite_dir=scene_work / "composite",
        masks_dir=scene_work / "masks",
        gen3c_dir=scene_work / "composite" / "gen3c_output",
        pose_dir=scene_work / "pose",
        smpl_fitting_dir=scene_work / "smpl_fitting",
        checkpoints_dir=scene_output / "checkpoints",
    )
