"""Multi-view SMPL fitting orchestration."""

from __future__ import annotations

from pathlib import Path

from studiorecon.pipeline.context import PipelineContext
from studiorecon.config.validation import ensure_work_dirs
from studiorecon.utils.commands import Command, python_module, run_command


def _resolve(root, path):
    path = Path(path)
    return path if path.is_absolute() else root / path


def smpl_fitting_commands(ctx: PipelineContext) -> list[Command]:
    cfg = ctx.config
    paths = ctx.paths
    return [
        Command(
            python_module(
                "studiorecon.preprocessing.smpl_fitting.fit",
                [
                    "--scene-data",
                    paths.scene_data,
                    "--scene-work",
                    paths.scene_work,
                    "--scene-output",
                    paths.scene_output,
                    "--nlf-checkpoint",
                    _resolve(paths.repo_root, cfg.checkpoints.nlf),
                    "--smpl-model",
                    _resolve(paths.repo_root, cfg.checkpoints.smpl),
                    "--gpu",
                    cfg.runtime.single_gpu,
                ],
            ),
            env_name=cfg.runtime.env_main,
            gpus=str(cfg.runtime.single_gpu),
            cwd=paths.repo_root,
        )
    ]


def smpl_mask_refinement_commands(ctx: PipelineContext) -> list[Command]:
    cfg = ctx.config
    paths = ctx.paths
    return [
        Command(
            python_module(
                "studiorecon.preprocessing.smpl_fitting.mask_refine",
                [
                    "--scene-work",
                    paths.scene_work,
                    "--scene-output",
                    paths.scene_output,
                    "--smpl-model",
                    _resolve(paths.repo_root, cfg.checkpoints.smpl),
                    "--gpu",
                    cfg.runtime.single_gpu,
                    "--refine-smpl",
                    "--install-support-masks",
                    "--install-refined-smpl",
                ],
            ),
            env_name=cfg.runtime.env_main,
            gpus=str(cfg.runtime.single_gpu),
            cwd=paths.repo_root,
        )
    ]


def run_smpl_fitting(ctx: PipelineContext, dry_run: bool = False) -> None:
    commands = smpl_fitting_commands(ctx)
    if dry_run:
        print("[multi-view-smpl-fitting] Commands:")
        for command in commands:
            print(f"  {command.display()}")
        return

    ensure_work_dirs(ctx.paths)
    for command in commands:
        run_command(command, conda_root=ctx.config.runtime.conda_root)


def run_smpl_mask_refinement(ctx: PipelineContext, dry_run: bool = False) -> None:
    commands = smpl_mask_refinement_commands(ctx)
    if dry_run:
        print("[smpl-mask-refinement] Commands:")
        for command in commands:
            print(f"  {command.display()}")
        return

    ensure_work_dirs(ctx.paths)
    for command in commands:
        run_command(command, conda_root=ctx.config.runtime.conda_root)
