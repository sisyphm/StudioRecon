"""Multi-view human pose estimation orchestration."""

from __future__ import annotations

from pathlib import Path

from studiorecon.pipeline.context import PipelineContext
from studiorecon.config.validation import ensure_work_dirs
from studiorecon.utils.commands import Command, python_module, run_command


def _remapped_gpus(gpus: str) -> str:
    count = len([x for x in gpus.split(",") if x.strip()])
    return ",".join(str(i) for i in range(count))


def _resolve(root, path):
    path = Path(path)
    return path if path.is_absolute() else root / path


def human_pose_estimation_commands(ctx: PipelineContext) -> list[Command]:
    cfg = ctx.config
    paths = ctx.paths
    commands: list[Command] = []

    for view_idx in cfg.scene.train_views:
        view_name = f"view_{view_idx}"
        commands.extend(
            [
                Command(
                    python_module(
                        "studiorecon.preprocessing.pose.single_view.prepare",
                        [
                            "--scene-data",
                            paths.scene_data,
                            "--scene-work",
                            paths.scene_work,
                            "--view",
                            view_name,
                        ],
                    ),
                    env_name=cfg.runtime.env_main,
                    cwd=paths.repo_root,
                ),
                Command(
                    (
                        "python",
                        "-m",
                        "studiorecon.preprocessing.pose.single_view.comotion",
                        "--view-work",
                        str(paths.pose_dir / "per_view" / view_name),
                        "--comotion-root",
                        str(paths.third_party_root / "ml-comotion"),
                        "--gpu",
                        str(cfg.runtime.single_gpu),
                    ),
                    env_name=cfg.runtime.env_comotion,
                    gpus=str(cfg.runtime.single_gpu),
                    cwd=paths.repo_root,
                ),
                Command(
                    python_module(
                        "studiorecon.preprocessing.pose.process_comotion",
                        [
                            "--data-dir",
                            paths.pose_dir / "per_view" / view_name,
                            "--comotion-root",
                            paths.third_party_root / "ml-comotion",
                            "--smpl-model",
                            _resolve(paths.repo_root, cfg.checkpoints.smpl),
                        ],
                    ),
                    env_name=cfg.runtime.env_comotion,
                    cwd=paths.repo_root,
                ),
                Command(
                    python_module(
                        "studiorecon.preprocessing.dwpose",
                        [
                            "--data-dir",
                            paths.pose_dir / "per_view" / view_name,
                            "--gpus",
                            cfg.runtime.gpus,
                            "--visualize",
                            "--conf-threshold",
                            0.3,
                            "--boundary-weight",
                            1.0,
                            "--boundary-length",
                            10,
                        ],
                    ),
                    env_name=cfg.runtime.env_main,
                    gpus=cfg.runtime.gpus,
                    cwd=paths.repo_root,
                ),
                Command(
                    python_module(
                        "studiorecon.preprocessing.pose.merge_2d3d",
                        ["--data-dir", paths.pose_dir / "per_view" / view_name],
                    ),
                    env_name=cfg.runtime.env_main,
                    cwd=paths.repo_root,
                ),
                Command(
                    python_module(
                        "studiorecon.preprocessing.person_segment",
                        [
                            "--data-dir",
                            paths.pose_dir / "per_view" / view_name,
                            "--sam-checkpoint-path",
                            _resolve(paths.repo_root, cfg.checkpoints.sam),
                            "--gpus",
                            _remapped_gpus(cfg.runtime.gpus),
                        ],
                    ),
                    env_name=cfg.runtime.env_sam,
                    gpus=cfg.runtime.gpus,
                    cwd=paths.repo_root,
                ),
                Command(
                    python_module(
                        "studiorecon.preprocessing.align_video_depths",
                        [
                            "--scene-data",
                            paths.scene_data,
                            "--scene-work",
                            paths.scene_work,
                            "--view",
                            view_name,
                            "--gpu",
                            0,
                            "--visualize",
                        ],
                    ),
                    env_name=cfg.runtime.env_main,
                    gpus=str(cfg.runtime.single_gpu),
                    cwd=paths.repo_root,
                ),
            ]
        )

    commands.append(
        Command(
            python_module(
                "studiorecon.preprocessing.pose.merge_multiview",
                [
                    "--pose-dir",
                    paths.pose_dir,
                    "--composite-dir",
                    paths.composite_dir,
                    "--views",
                    ",".join(f"view_{v}" for v in cfg.scene.train_views),
                    "--reference-view",
                    cfg.scene.reference_view,
                    "--num-humans",
                    cfg.scene.num_humans,
                    "--init-frame-idx",
                    cfg.scene.init_frame,
                ],
            ),
            env_name=cfg.runtime.env_main,
            gpus=cfg.runtime.gpus,
            cwd=paths.repo_root,
        )
    )
    return commands


def run_human_pose_estimation(ctx: PipelineContext, dry_run: bool = False) -> None:
    commands = human_pose_estimation_commands(ctx)
    if dry_run:
        print("[multi-view-human-pose-estimation] Commands:")
        for command in commands:
            print(f"  {command.display()}")
        return

    ensure_work_dirs(ctx.paths)
    for command in commands:
        run_command(command, conda_root=ctx.config.runtime.conda_root)
