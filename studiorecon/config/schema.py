"""Typed configuration objects for StudioRecon.

Scene metadata, filesystem layout, and training constants live in one YAML
config as the public source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SceneConfig:
    name: str
    num_humans: int
    train_views: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
    eval_views: list[int] = field(default_factory=list)
    reference_view: str = "auto"
    init_frame: int | str = "auto"
    text_prompt: str = "person"


@dataclass(slots=True)
class PathsConfig:
    data_root: Path = Path("data")
    work_root: Path = Path("work")
    output_root: Path = Path("outputs")
    third_party_root: Path = Path("third_party")
    checkpoint_root: Path = Path("checkpoints")


@dataclass(slots=True)
class RuntimeConfig:
    gpus: str = "0"
    single_gpu: int = 0
    conda_root: Path | None = None
    env_main: str = "studiorecon"
    env_sam3: str = "sam3"
    env_gen3c: str = "cosmos-predict1"
    env_difix: str = "difix"
    env_comotion: str = "comotion"
    env_sam: str = "sam"


@dataclass(slots=True)
class CheckpointsConfig:
    sam3: Path | None = None
    nlf: Path = Path("checkpoints/nlf_l_multi_0.3.2.torchscript")
    smpl: Path = Path("checkpoints/smpl/SMPL_NEUTRAL.pkl")
    sam: Path = Path("checkpoints/sam/sam_vit_h_4b8939.pth")


@dataclass(slots=True)
class TrainingConfig:
    experiment: str = "default"
    background_iterations: int = 7000
    human_iterations: int = 5000


@dataclass(slots=True)
class Gen3CRefinementConfig:
    enabled: bool = True
    model_name: str = "nvidia/difix_ref"
    timestep: int = 100
    postprocess: str = "unsharp_mild"


@dataclass(slots=True)
class DenseBackgroundConfig:
    sample_stride: int = 12
    max_views: int | None = None
    batch_size: int = 8
    mask_dilation: int = 21
    max_points_per_view: int = 8000
    voxel_size: float = 0.008
    max_total_points: int = 500000


@dataclass(slots=True)
class HumanGaussianConfig:
    smpl_refinement_enabled: bool = True
    smpl_refinement_start: int = 100
    smpl_refinement_stop: int = 0
    smpl_refine_translation: bool = True
    smpl_refine_pose: bool = True
    smpl_translation_control_interval: int = 8
    smpl_pose_control_interval: int = 24
    smpl_translation_lr: float = 1.0e-4
    smpl_pose_lr: float = 3.0e-5
    smpl_max_translation_delta: float = 0.12
    smpl_max_pose_delta: float = 0.25
    smpl_prior_weight: float = 1.0
    smpl_smooth_weight: float = 0.25
    smpl_acceleration_weight: float = 80.0


@dataclass(slots=True)
class StudioReconConfig:
    scene: SceneConfig
    paths: PathsConfig = field(default_factory=PathsConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    checkpoints: CheckpointsConfig = field(default_factory=CheckpointsConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    gen3c_refinement: Gen3CRefinementConfig = field(default_factory=Gen3CRefinementConfig)
    dense_background: DenseBackgroundConfig = field(default_factory=DenseBackgroundConfig)
    human_gaussian: HumanGaussianConfig = field(default_factory=HumanGaussianConfig)


def _dataclass_from_dict(cls: type, data: dict[str, Any] | None):
    values = data or {}
    field_names = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    unexpected = sorted(set(values) - field_names)
    if unexpected:
        raise ValueError(f"Unexpected keys for {cls.__name__}: {', '.join(unexpected)}")
    return cls(**values)


def config_from_dict(data: dict[str, Any]) -> StudioReconConfig:
    if "scene" not in data:
        raise ValueError("Config must contain a 'scene' section")

    return StudioReconConfig(
        scene=_dataclass_from_dict(SceneConfig, data.get("scene")),
        paths=_dataclass_from_dict(PathsConfig, data.get("paths")),
        runtime=_dataclass_from_dict(RuntimeConfig, data.get("runtime")),
        checkpoints=_dataclass_from_dict(CheckpointsConfig, data.get("checkpoints")),
        training=_dataclass_from_dict(TrainingConfig, data.get("training")),
        gen3c_refinement=_dataclass_from_dict(Gen3CRefinementConfig, data.get("gen3c_refinement")),
        dense_background=_dataclass_from_dict(DenseBackgroundConfig, data.get("dense_background")),
        human_gaussian=_dataclass_from_dict(HumanGaussianConfig, data.get("human_gaussian")),
    )
