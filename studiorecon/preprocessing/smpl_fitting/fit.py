"""Fit globally consistent SMPL trajectories for StudioRecon."""

from __future__ import annotations

import argparse
from pathlib import Path

def _smpl_root(path: Path) -> Path:
    if path.is_file():
        return path.parent
    return path


def run(
    scene_data: Path,
    scene_work: Path,
    scene_output: Path,
    nlf_checkpoint: Path,
    smpl_model: Path,
    gpu: int,
) -> None:
    if not (scene_work / "pose" / "merged_result.pkl").exists():
        raise FileNotFoundError(f"Multiview merged pose result not found: {scene_work / 'pose' / 'merged_result.pkl'}")
    if not (scene_work / "composite").exists():
        raise FileNotFoundError(f"Composite workspace not found: {scene_work / 'composite'}")

    from studiorecon.config.smpl_fitting import SMPLFittingConfig
    from studiorecon.human.pose_estimation.smpl_fitting import main as fit_smpl_main

    cfg = SMPLFittingConfig(
        data_path=str(scene_work),
        model_path=str(scene_output),
        scene_data_path=str(scene_data),
        gpu=gpu,
    )
    cfg.nlf_model_path = str(nlf_checkpoint)
    cfg.smpl_model_path = str(_smpl_root(smpl_model))
    cfg.use_wandb = False
    fit_smpl_main(cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-data", type=Path, required=True)
    parser.add_argument("--scene-work", type=Path, required=True)
    parser.add_argument("--scene-output", type=Path, required=True)
    parser.add_argument("--nlf-checkpoint", type=Path, required=True)
    parser.add_argument("--smpl-model", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args(argv)
    run(
        scene_data=args.scene_data,
        scene_work=args.scene_work,
        scene_output=args.scene_output,
        nlf_checkpoint=args.nlf_checkpoint,
        smpl_model=args.smpl_model,
        gpu=args.gpu,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
