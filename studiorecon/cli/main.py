"""StudioRecon command line interface."""

from __future__ import annotations

import argparse

from studiorecon.pipeline.context import load_context
from studiorecon.cli.plan import PIPELINE_PHASES, format_plan
from studiorecon.config.validation import ensure_work_dirs, validate_input_scene
from studiorecon.pipeline.dense_background import run_dense_background_initialization
from studiorecon.pipeline.gaussian_reconstruction import run_training
from studiorecon.pipeline.human_pose import run_human_pose_estimation
from studiorecon.pipeline.sparse_to_dense import run_preprocessing
from studiorecon.pipeline.smpl_fitting import run_smpl_fitting, run_smpl_mask_refinement


STAGES = (
    "all",
    "sparse",
    "sparse-masks",
    "sparse-pi3",
    "sparse-gen3c",
    "sparse-gen3c-refine",
    "sparse-gen3c-masks",
    "pose",
    "smpl",
    "smpl-refine",
    "dense-background-init",
    "gaussian",
    "gaussian-background",
    "gaussian-human",
)

STAGE_LABELS = {
    "sparse": [PIPELINE_PHASES[0]],
    "sparse-masks": ["sparse-to-dense view synthesis: SAM3 masks for raw training views"],
    "sparse-pi3": ["sparse-to-dense view synthesis: composite workspace and Pi3 cameras/depth"],
    "sparse-gen3c": ["sparse-to-dense view synthesis: GEN3C generated views"],
    "sparse-gen3c-refine": ["sparse-to-dense view synthesis: reference-guided GEN3C refinement"],
    "sparse-gen3c-masks": ["sparse-to-dense view synthesis: SAM3 masks for GEN3C views"],
    "pose": [PIPELINE_PHASES[1]],
    "smpl": [PIPELINE_PHASES[2]],
    "smpl-refine": [PIPELINE_PHASES[3]],
    "dense-background-init": [PIPELINE_PHASES[4]],
    "gaussian": [PIPELINE_PHASES[5]],
    "gaussian-background": ["decoupled Gaussian reconstruction: background Gaussians"],
    "gaussian-human": ["decoupled Gaussian reconstruction: dynamic human Gaussians"],
}


def _add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="Path to a StudioRecon scene YAML config.")
    parser.add_argument("--repo-root", default=None, help="Repository root. Defaults to current working directory.")
    parser.add_argument("--gpus", default=None, help="Override runtime.gpus from the config.")
    parser.add_argument("--conda-root", default=None, help="Conda root used for per-stage environment activation.")
    parser.add_argument("--stage", choices=STAGES, default="all", help="Run only one pipeline stage/substage.")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned work without executing models.")


def _normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.config is None:
        raise SystemExit("--config is required")
    return args


def _load(args: argparse.Namespace):
    ctx = load_context(args.config, repo_root=args.repo_root)
    if args.gpus is not None:
        ctx.config.runtime.gpus = args.gpus
        ctx.config.runtime.single_gpu = int(args.gpus.split(",")[0])
    if args.conda_root is not None:
        ctx.config.runtime.conda_root = args.conda_root
    return ctx


def _stage_labels(stage: str) -> list[str]:
    if stage == "all":
        return PIPELINE_PHASES
    return STAGE_LABELS[stage]


def _run_selected_stage(ctx, stage: str, dry_run: bool) -> None:
    if stage == "all":
        run_preprocessing(ctx, dry_run=dry_run)
        run_human_pose_estimation(ctx, dry_run=dry_run)
        run_smpl_fitting(ctx, dry_run=dry_run)
        run_smpl_mask_refinement(ctx, dry_run=dry_run)
        run_dense_background_initialization(ctx, dry_run=dry_run)
        run_training(ctx, dry_run=dry_run)
        return
    if stage == "sparse":
        run_preprocessing(ctx, dry_run=dry_run)
        return
    if stage.startswith("sparse-"):
        substage = stage.removeprefix("sparse-")
        run_preprocessing(ctx, dry_run=dry_run, substage=substage)
        return
    if stage == "pose":
        run_human_pose_estimation(ctx, dry_run=dry_run)
        return
    if stage == "smpl":
        run_smpl_fitting(ctx, dry_run=dry_run)
        return
    if stage == "smpl-refine":
        run_smpl_mask_refinement(ctx, dry_run=dry_run)
        return
    if stage == "dense-background-init":
        run_dense_background_initialization(ctx, dry_run=dry_run)
        return
    if stage == "gaussian":
        run_training(ctx, dry_run=dry_run)
        return
    if stage == "gaussian-background":
        run_training(ctx, dry_run=dry_run, phase="background")
        return
    if stage == "gaussian-human":
        run_training(ctx, dry_run=dry_run, phase="human")
        return
    raise ValueError(f"Unknown stage: {stage}")


def _run_pipeline(args: argparse.Namespace) -> int:
    ctx = _load(args)
    print(format_plan(ctx, _stage_labels(args.stage)))

    missing = validate_input_scene(ctx.paths, ctx.config.scene.train_views, ctx.config.scene.eval_views)
    if missing:
        print("\nMissing input view directories:")
        for path in missing:
            print(f"  - {path}")
        if not args.dry_run:
            return 2

    _run_selected_stage(ctx, args.stage, args.dry_run)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="studiorecon")
    _add_args(parser)
    parser.set_defaults(func=_run_pipeline)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = _normalize_args(parser.parse_args(argv))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
