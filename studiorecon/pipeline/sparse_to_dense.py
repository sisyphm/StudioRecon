"""Sparse-to-dense view synthesis orchestration for StudioRecon."""

from __future__ import annotations

import json
from pathlib import Path

from studiorecon.pipeline.context import PipelineContext
from studiorecon.config.validation import ensure_work_dirs
from studiorecon.preprocessing.composite import prepare_composite
from studiorecon.utils.commands import Command, python_module, run_command


def _text_prompt(ctx: PipelineContext) -> str:
    prompt_file = ctx.paths.scene_data / "text_prompt.txt"
    if prompt_file.exists():
        prompt = prompt_file.read_text(encoding="utf-8").strip()
        if prompt:
            return prompt
    return ctx.config.scene.text_prompt


def _sam3_checkpoint_args(ctx: PipelineContext) -> list[object]:
    checkpoint = ctx.config.checkpoints.sam3
    if checkpoint is None:
        return []
    checkpoint_path = Path(checkpoint)
    path = checkpoint_path if checkpoint_path.is_absolute() else ctx.paths.repo_root / checkpoint_path
    return ["--checkpoint-path", path]


def _sam3_mask_commands(ctx: PipelineContext) -> list[Command]:
    cfg = ctx.config
    paths = ctx.paths
    text_prompt = _text_prompt(ctx)
    commands: list[Command] = []
    for view_idx in cfg.scene.train_views:
        view_name = f"view_{view_idx}"
        input_dir = paths.video_dir / view_name
        output_dir = paths.masks_dir / view_name
        reverse_dir = paths.masks_dir / f"{view_name}_reverse"
        base_args = [
            "--input-dir",
            input_dir,
            "--text-prompt",
            text_prompt,
            "--gpus",
            cfg.runtime.gpus,
            "--sam3-root",
            paths.third_party_root / "sam3",
            *_sam3_checkpoint_args(ctx),
        ]
        commands.append(
            Command(
                python_module(
                    "studiorecon.preprocessing.sam3_masks",
                    [*base_args, "--output-dir", output_dir],
                ),
                env_name=cfg.runtime.env_sam3,
                gpus=cfg.runtime.gpus,
                cwd=paths.repo_root,
            )
        )
        commands.append(
            Command(
                python_module(
                    "studiorecon.preprocessing.sam3_masks",
                    [*base_args, "--output-dir", reverse_dir, "--reverse-mask"],
                ),
                env_name=cfg.runtime.env_sam3,
                gpus=cfg.runtime.gpus,
                cwd=paths.repo_root,
            )
        )
    return commands


def _pi3_command(ctx: PipelineContext) -> Command:
    cfg = ctx.config
    args: list[object] = [
        "--composite-path",
        ctx.paths.composite_dir,
        "--num-views",
        len(cfg.scene.train_views),
        "--device",
        "cuda",
        "--save-gen3c",
        "--gen3c-target-size",
        704,
        1280,
        "--gen3c-trajectory",
        "--gen3c-num-per-pair",
        119,
    ]
    if cfg.scene.eval_views:
        args.extend(["--eval-views", *cfg.scene.eval_views])
    return Command(
        python_module("studiorecon.preprocessing.pi3_reconstruction", args),
        env_name=cfg.runtime.env_main,
        gpus=cfg.runtime.gpus,
        cwd=ctx.paths.repo_root,
    )


def _gen3c_command(ctx: PipelineContext) -> Command:
    cfg = ctx.config
    first_gpu = int(cfg.runtime.gpus.split(",")[0])
    return Command(
        python_module(
            "studiorecon.preprocessing.gen3c_generation",
            [
                "--composite-path",
                ctx.paths.composite_dir,
                "--gpus",
                cfg.runtime.gpus,
                "--num-video-frames",
                121,
                "--guidance-scale",
                1.0,
                "--master-port",
                29500 + first_gpu,
                "--checkpoint-dir",
                ctx.paths.third_party_root / "GEN3C" / "checkpoints",
                "--gen3c-root",
                ctx.paths.third_party_root / "GEN3C",
            ],
        ),
        env_name=cfg.runtime.env_gen3c,
        gpus=cfg.runtime.gpus,
        cwd=ctx.paths.repo_root,
    )


def _gen3c_mask_command(ctx: PipelineContext) -> Command:
    cfg = ctx.config
    text_prompt = _text_prompt(ctx)
    input_dir = ctx.paths.gen3c_dir / "images_refined"
    manifest_path = ctx.paths.gen3c_dir / "refinement_manifest.json"
    use_refined = False
    if manifest_path.exists() and input_dir.exists():
        try:
            use_refined = json.loads(manifest_path.read_text(encoding="utf-8")).get("complete") is True
        except json.JSONDecodeError:
            use_refined = False
    if not use_refined:
        input_dir = ctx.paths.gen3c_dir / "images"
    return Command(
        python_module(
            "studiorecon.preprocessing.sam3_masks",
            [
                "--input-dir",
                input_dir,
                "--output-dir",
                ctx.paths.gen3c_dir / "masks",
                "--text-prompt",
                text_prompt,
                "--gpus",
                cfg.runtime.gpus,
                "--sam3-root",
                ctx.paths.third_party_root / "sam3",
                *_sam3_checkpoint_args(ctx),
            ],
        ),
        env_name=cfg.runtime.env_sam3,
        gpus=cfg.runtime.gpus,
        cwd=ctx.paths.repo_root,
    )


def _gen3c_refinement_command(ctx: PipelineContext) -> Command:
    cfg = ctx.config
    args: list[object] = [
        "--composite-path",
        ctx.paths.composite_dir,
        "--model-name",
        cfg.gen3c_refinement.model_name,
        "--timestep",
        cfg.gen3c_refinement.timestep,
        "--postprocess",
        cfg.gen3c_refinement.postprocess,
        "--device",
        "cuda",
        "--train-views",
        *cfg.scene.train_views,
    ]
    return Command(
        python_module("studiorecon.preprocessing.gen3c_refinement", args),
        env_name=cfg.runtime.env_difix,
        gpus=str(cfg.runtime.single_gpu),
        cwd=ctx.paths.repo_root,
    )


def preprocessing_commands(ctx: PipelineContext) -> list[Command]:
    commands = [
        *_sam3_mask_commands(ctx),
        _pi3_command(ctx),
        _gen3c_command(ctx),
    ]
    if ctx.config.gen3c_refinement.enabled:
        commands.append(_gen3c_refinement_command(ctx))
    commands.append(_gen3c_mask_command(ctx))
    return commands


def preprocessing_substage_commands(ctx: PipelineContext, substage: str) -> list[Command]:
    if substage == "all":
        return preprocessing_commands(ctx)
    if substage == "masks":
        return _sam3_mask_commands(ctx)
    if substage == "pi3":
        return [_pi3_command(ctx)]
    if substage == "gen3c":
        return [_gen3c_command(ctx)]
    if substage == "gen3c-refine":
        return [_gen3c_refinement_command(ctx)]
    if substage == "gen3c-masks":
        return [_gen3c_mask_command(ctx)]
    raise ValueError(f"Unknown sparse-to-dense substage: {substage}")


def run_preprocessing(ctx: PipelineContext, dry_run: bool = False, substage: str = "all") -> None:
    commands = preprocessing_substage_commands(ctx, substage)

    if dry_run:
        print(f"[sparse-to-dense-view-synthesis:{substage}] Commands:")
        if substage in {"all", "pi3"}:
            print("  [python] prepare_composite(config, paths)")
        for command in commands:
            print(f"  {command.display()}")
        return

    ensure_work_dirs(ctx.paths)
    if substage in {"all", "masks"}:
        for command in _sam3_mask_commands(ctx):
            run_command(command, conda_root=ctx.config.runtime.conda_root)
    if substage in {"all", "pi3"}:
        prepare_composite(ctx.config, ctx.paths)
        run_command(_pi3_command(ctx), conda_root=ctx.config.runtime.conda_root)
    if substage in {"all", "gen3c"}:
        run_command(_gen3c_command(ctx), conda_root=ctx.config.runtime.conda_root)
    if substage == "gen3c-refine" or (substage == "all" and ctx.config.gen3c_refinement.enabled):
        run_command(_gen3c_refinement_command(ctx), conda_root=ctx.config.runtime.conda_root)
    if substage in {"all", "gen3c-masks"}:
        run_command(_gen3c_mask_command(ctx), conda_root=ctx.config.runtime.conda_root)
