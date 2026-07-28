"""Decoupled Gaussian reconstruction orchestration."""

from __future__ import annotations

from typing import Literal

from studiorecon.pipeline.context import PipelineContext
from studiorecon.config.validation import ensure_work_dirs
from studiorecon.utils.commands import Command, python_module, run_command


GaussianPhase = Literal["all", "background", "human"]


def training_commands(ctx: PipelineContext, phase: GaussianPhase = "all") -> list[Command]:
    cfg = ctx.config
    paths = ctx.paths
    exp = f"{cfg.scene.name.replace('/', '_')}_{cfg.training.experiment}"
    bg_checkpoint = paths.scene_output / f"{exp}_background" / f"iteration_{cfg.training.background_iterations}" / "checkpoint.pth"

    common = [
        "--scene-data",
        paths.scene_data,
        "--scene-work",
        paths.scene_work,
        "--scene-output",
        paths.scene_output,
        "--experiment",
        exp,
        "--smpl-model",
        paths.repo_root / cfg.checkpoints.smpl,
    ]

    background_args: list[object] = [
        *common,
        "--phase",
        "background",
        "--iterations",
        cfg.training.background_iterations,
        "--sh-degree",
        3,
        "--lambda-dssim",
        0.3,
        "--densify-until-iter",
        3000,
        "--mask-dilation",
        21,
        "--use-lpips-loss",
        "--use-density-reg-loss",
    ]

    human_args: list[object] = [
        *common,
        "--phase",
        "human",
        "--iterations",
        cfg.training.human_iterations,
        "--background-checkpoint",
        bg_checkpoint,
        "--use-deform",
        "--use-mask-loss",
        "--use-density-reg-loss",
        "--use-lpips-loss",
        "--upsample-smpl-subdivisions",
        1,
    ]
    if cfg.human_gaussian.smpl_refinement_enabled:
        human_args.extend(
            [
                "--human-smpl-refinement",
                "--human-smpl-refinement-start",
                cfg.human_gaussian.smpl_refinement_start,
                "--human-smpl-refinement-stop",
                cfg.human_gaussian.smpl_refinement_stop,
                "--human-smpl-translation-control-interval",
                cfg.human_gaussian.smpl_translation_control_interval,
                "--human-smpl-pose-control-interval",
                cfg.human_gaussian.smpl_pose_control_interval,
                "--human-smpl-translation-lr",
                cfg.human_gaussian.smpl_translation_lr,
                "--human-smpl-pose-lr",
                cfg.human_gaussian.smpl_pose_lr,
                "--human-smpl-max-translation-delta",
                cfg.human_gaussian.smpl_max_translation_delta,
                "--human-smpl-max-pose-delta",
                cfg.human_gaussian.smpl_max_pose_delta,
                "--human-smpl-prior-weight",
                cfg.human_gaussian.smpl_prior_weight,
                "--human-smpl-smooth-weight",
                cfg.human_gaussian.smpl_smooth_weight,
                "--human-smpl-acceleration-weight",
                cfg.human_gaussian.smpl_acceleration_weight,
            ]
        )
        if not cfg.human_gaussian.smpl_refine_translation:
            human_args.append("--no-human-smpl-refine-translation")
        if not cfg.human_gaussian.smpl_refine_pose:
            human_args.append("--no-human-smpl-refine-pose")

    commands = {
        "background": Command(
            python_module("studiorecon.training.train_gaussians", background_args),
            env_name=cfg.runtime.env_main,
            gpus=str(cfg.runtime.single_gpu),
            cwd=paths.repo_root,
        ),
        "human": Command(
            python_module("studiorecon.training.train_gaussians", human_args),
            env_name=cfg.runtime.env_main,
            gpus=str(cfg.runtime.single_gpu),
            cwd=paths.repo_root,
        ),
    }

    if phase == "all":
        return [commands["background"], commands["human"]]
    return [commands[phase]]


def run_training(ctx: PipelineContext, dry_run: bool = False, phase: GaussianPhase = "all") -> None:
    commands = training_commands(ctx, phase=phase)
    label = "decoupled-gaussian-reconstruction" if phase == "all" else f"decoupled-gaussian-reconstruction:{phase}"
    if dry_run:
        print(f"[{label}] Commands:")
        for command in commands:
            print(f"  {command.display()}")
        return

    ensure_work_dirs(ctx.paths)
    for command in commands:
        run_command(command, conda_root=ctx.config.runtime.conda_root)
