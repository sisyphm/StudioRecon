"""Train StudioRecon background and human Gaussians."""

from __future__ import annotations

import argparse
import os
import runpy
import shutil
import sys
from pathlib import Path


def existing_iterations(experiment_dir: Path) -> list[int]:
    """Iterations already saved under an experiment directory."""
    if not experiment_dir.is_dir():
        return []
    return sorted(
        int(path.name.split("_")[-1])
        for path in experiment_dir.glob("iteration_*")
        if path.is_dir() and path.name.split("_")[-1].isdigit()
    )


def check_existing_outputs(experiment_dir: Path, iterations: int, clear: bool) -> None:
    """Guard against mixing a new run with results from a previous one.

    Training only overwrites the iterations it saves, so a shorter rerun leaves
    higher iteration directories from an earlier run in place. Anything that
    later loads "the latest iteration" then silently combines two runs.
    """
    stale = [it for it in existing_iterations(experiment_dir) if it > iterations]
    if not stale:
        return
    if clear:
        for iteration in stale:
            shutil.rmtree(experiment_dir / f"iteration_{iteration}")
        print(f"[train] Removed stale iterations {stale} from {experiment_dir}")
        return
    print(
        f"[train WARNING] {experiment_dir} already holds iterations {stale} from an "
        f"earlier run, beyond the {iterations} this run will save.\n"
        f"[train WARNING] They will remain and are newer than this run's output, so "
        f"anything loading the latest iteration would mix the two runs.\n"
        f"[train WARNING] Pass --clear-stale-iterations to remove them, or use a "
        f"different --experiment name."
    )


def run(args: argparse.Namespace) -> None:
    if args.phase == "human" and args.background_checkpoint is not None and not args.background_checkpoint.exists():
        raise FileNotFoundError(f"Background checkpoint not found: {args.background_checkpoint}")

    if not (args.scene_work / "composite").exists():
        raise FileNotFoundError(f"Composite workspace not found: {args.scene_work / 'composite'}")
    if not (args.scene_output / "humans").exists():
        raise FileNotFoundError(f"Human fitting artifacts not found: {args.scene_output / 'humans'}")

    exp_name = f"{args.experiment}_{args.phase}"
    check_existing_outputs(
        args.scene_output / exp_name, args.iterations, args.clear_stale_iterations
    )
    save_iterations = ["1000", "3000", str(args.iterations)]
    cli_args = [
        "train_humans",
        "--model_path", str(args.scene_output),
        "--source_path", str(args.scene_work),
        "--background_path", str(args.scene_work / "composite"),
        "--mask_path", str(args.scene_work / "composite" / "human_masks"),
        "--data_device", "cpu",
        "--exp_name", exp_name,
        "--iterations", str(args.iterations),
        "--save_iterations", *save_iterations,
        "--test_iterations", *save_iterations,
        "--phase", args.phase,
        "--sh_degree", str(args.sh_degree),
        "--eval_with_black_bg",
        "--random_background",
        "--lambda_dssim", str(args.lambda_dssim),
        "--densify_until_iter", str(args.densify_until_iter),
        "--max_background_gaussians", str(args.max_background_gaussians),
        "--background_densify_fraction", str(args.background_densify_fraction),
        "--smpl_model_path", str(args.smpl_model),
        "--human_dir", "humans",
    ]

    if args.use_lpips_loss:
        cli_args.append("--use_lpips_loss")
    if args.use_density_reg_loss:
        cli_args.append("--use_density_reg_loss")
    if args.phase == "human":
        cli_args.extend(["--background_checkpoint", str(args.background_checkpoint)])
        if args.use_deform:
            cli_args.append("--use_deform")
        if args.use_mask_loss:
            cli_args.append("--use_mask_loss")
        if args.human_smpl_refinement:
            cli_args.append("--human_smpl_refinement")
            cli_args.extend(["--human_smpl_refinement_start", str(args.human_smpl_refinement_start)])
            cli_args.extend(["--human_smpl_refinement_stop", str(args.human_smpl_refinement_stop)])
            cli_args.extend(["--human_smpl_translation_control_interval", str(args.human_smpl_translation_control_interval)])
            cli_args.extend(["--human_smpl_pose_control_interval", str(args.human_smpl_pose_control_interval)])
            cli_args.extend(["--human_smpl_max_translation_delta", str(args.human_smpl_max_translation_delta)])
            cli_args.extend(["--human_smpl_max_pose_delta", str(args.human_smpl_max_pose_delta)])
            cli_args.extend(["--human_smpl_translation_lr", str(args.human_smpl_translation_lr)])
            cli_args.extend(["--human_smpl_pose_lr", str(args.human_smpl_pose_lr)])
            cli_args.extend(["--lambda_human_smpl_prior", str(args.human_smpl_prior_weight)])
            cli_args.extend(["--lambda_human_smpl_smooth", str(args.human_smpl_smooth_weight)])
            cli_args.extend(["--lambda_human_smpl_acceleration", str(args.human_smpl_acceleration_weight)])
            if not args.human_smpl_refine_translation:
                cli_args.append("--no_human_smpl_refine_translation")
            if not args.human_smpl_refine_pose:
                cli_args.append("--no_human_smpl_refine_pose")
        cli_args.extend(["--upsample_smpl_subdivisions", str(args.upsample_smpl_subdivisions)])

    old_argv = sys.argv
    old_smpl_env = os.environ.get("STUDIORECON_SMPL_MODEL")
    try:
        sys.argv = cli_args
        os.environ["STUDIORECON_SMPL_MODEL"] = str(args.smpl_model)
        runpy.run_module("studiorecon.gaussian.training.train_humans", run_name="__main__")
    finally:
        sys.argv = old_argv
        if old_smpl_env is None:
            os.environ.pop("STUDIORECON_SMPL_MODEL", None)
        else:
            os.environ["STUDIORECON_SMPL_MODEL"] = old_smpl_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-data", type=Path, required=True)
    parser.add_argument("--scene-work", type=Path, required=True)
    parser.add_argument("--scene-output", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--phase", choices=["background", "human"], required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--background-checkpoint", type=Path, default=None)
    parser.add_argument("--smpl-model", type=Path, default=Path("checkpoints/smpl"))
    parser.add_argument("--sh-degree", type=int, default=3)
    parser.add_argument("--lambda-dssim", type=float, default=0.3)
    parser.add_argument("--densify-until-iter", type=int, default=3000)
    parser.add_argument("--max-background-gaussians", type=int, default=1_000_000)
    parser.add_argument("--background-densify-fraction", type=float, default=0.2)
    parser.add_argument("--mask-dilation", type=int, default=21)
    parser.add_argument("--use-deform", action="store_true")
    parser.add_argument("--use-mask-loss", action="store_true")
    parser.add_argument("--use-density-reg-loss", action="store_true")
    parser.add_argument("--use-lpips-loss", action="store_true")
    parser.add_argument("--upsample-smpl-subdivisions", type=int, default=1)
    parser.add_argument(
        "--clear-stale-iterations",
        action="store_true",
        help="Remove iteration directories from an earlier, longer run before training.",
    )
    parser.add_argument("--human-smpl-refinement", action="store_true")
    parser.add_argument("--human-smpl-refinement-start", type=int, default=100)
    parser.add_argument("--human-smpl-refinement-stop", type=int, default=0)
    parser.add_argument("--human-smpl-refine-translation", dest="human_smpl_refine_translation", action="store_true", default=True)
    parser.add_argument("--no-human-smpl-refine-translation", dest="human_smpl_refine_translation", action="store_false")
    parser.add_argument("--human-smpl-refine-pose", dest="human_smpl_refine_pose", action="store_true", default=True)
    parser.add_argument("--no-human-smpl-refine-pose", dest="human_smpl_refine_pose", action="store_false")
    parser.add_argument("--human-smpl-translation-control-interval", type=int, default=8)
    parser.add_argument("--human-smpl-pose-control-interval", type=int, default=24)
    parser.add_argument("--human-smpl-translation-lr", type=float, default=1.0e-4)
    parser.add_argument("--human-smpl-pose-lr", type=float, default=3.0e-5)
    parser.add_argument("--human-smpl-max-translation-delta", type=float, default=0.12)
    parser.add_argument("--human-smpl-max-pose-delta", type=float, default=0.25)
    parser.add_argument("--human-smpl-prior-weight", type=float, default=1.0)
    parser.add_argument("--human-smpl-smooth-weight", type=float, default=0.25)
    parser.add_argument("--human-smpl-acceleration-weight", type=float, default=80.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
