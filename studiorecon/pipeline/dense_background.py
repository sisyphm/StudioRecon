"""Dense background point-cloud initialization from GEN3C views."""

from __future__ import annotations

from studiorecon.config.validation import ensure_work_dirs
from studiorecon.pipeline.context import PipelineContext
from studiorecon.utils.commands import Command, python_module, run_command


def dense_background_commands(ctx: PipelineContext) -> list[Command]:
    cfg = ctx.config
    dense = cfg.dense_background
    args: list[object] = [
        "--scene-work",
        ctx.paths.scene_work,
        "--pi3-root",
        ctx.paths.third_party_root / "Pi3",
        "--gpu",
        cfg.runtime.single_gpu,
        "--sample-stride",
        dense.sample_stride,
        "--batch-size",
        dense.batch_size,
        "--mask-dilation",
        dense.mask_dilation,
        "--max-points-per-view",
        dense.max_points_per_view,
        "--voxel-size",
        dense.voxel_size,
        "--max-total-points",
        dense.max_total_points,
    ]
    if dense.max_views is not None:
        args.extend(["--max-views", dense.max_views])

    return [
        Command(
            python_module("studiorecon.preprocessing.dense_background_init", args),
            env_name=cfg.runtime.env_main,
            gpus=str(cfg.runtime.single_gpu),
            cwd=ctx.paths.repo_root,
        )
    ]


def run_dense_background_initialization(ctx: PipelineContext, dry_run: bool = False) -> None:
    commands = dense_background_commands(ctx)
    if dry_run:
        print("[dense-background-initialization] Commands:")
        for command in commands:
            print(f"  {command.display()}")
        return

    ensure_work_dirs(ctx.paths)
    for command in commands:
        run_command(command, conda_root=ctx.config.runtime.conda_root)
