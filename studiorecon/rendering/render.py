"""Render a trained StudioRecon scene along one or more camera trajectories.

Loads the trained background and human Gaussians for an experiment and renders
video from the selected trajectories. Rendered video is enhanced with the
recursive DiFiX module by default, which is the configuration used for the
paper videos; pass ``--no-enhance`` to keep the raw Gaussian render.

```bash
python -m studiorecon.rendering.render \
  --scene-data data/<scene> \
  --scene-work work/<scene> \
  --scene-output outputs/<scene> \
  --experiment <experiment> \
  --trajectory orbit dolly
```
"""

from __future__ import annotations

import argparse
from pathlib import Path


#: User-facing trajectory name -> renderer type, with a short description.
TRAJECTORIES: dict[str, tuple[str, str]] = {
    "input": ("gt", "The captured camera views, for side-by-side comparison."),
    "orbit": ("circle", "Lateral orbit around the input camera path."),
    "dolly": ("wave", "Dolly in and out along the camera viewing direction."),
    "static": ("fix", "Single fixed camera with a slightly widened field of view."),
    "static-orbit": ("fix_circle", "Orbit around a single fixed viewpoint."),
    "smooth": ("mean", "Temporally smoothed version of the input camera path."),
    "smooth-orbit": ("mean_circle", "Smoothed camera path with a small orbit."),
}

DEFAULT_TRAJECTORIES = ("orbit", "dolly")


def _resolve_iteration(scene_output: Path, exp_name: str, requested: int | None) -> int:
    exp_dir = scene_output / exp_name
    if not exp_dir.is_dir():
        raise FileNotFoundError(
            f"Experiment directory not found: {exp_dir}. Train the human phase first."
        )
    available = sorted(
        int(p.name.split("_")[-1])
        for p in exp_dir.glob("iteration_*")
        if (p / "checkpoint.pth").is_file()
    )
    if not available:
        raise FileNotFoundError(f"No iteration_*/checkpoint.pth under {exp_dir}")
    if requested is None:
        if len(available) > 1:
            print(
                f"[render] Iterations available: {available}; using {available[-1]}. "
                f"Pass --iteration to choose another."
            )
        return available[-1]
    if requested not in available:
        raise FileNotFoundError(
            f"Iteration {requested} not found under {exp_dir}. Available: {available}"
        )
    return requested


def _build_params(args: argparse.Namespace, exp_name: str):
    """Construct the ModelParams/OptimizationParams/PipelineParams triple."""
    from argparse import ArgumentParser

    from studiorecon.config.gaussian_training import (
        ModelParams,
        OptimizationParams,
        PipelineParams,
    )

    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    argv = [
        "--model_path", str(args.scene_output),
        "--source_path", str(args.scene_work),
        "--background_path", str(args.scene_work / "composite"),
        "--mask_path", str(args.scene_work / "composite" / "human_masks"),
        "--smpl_model_path", str(args.smpl_model),
        "--data_device", "cpu",
        "--sh_degree", str(args.sh_degree),
        "--eval_with_black_bg",
        "--upsample_smpl_subdivisions", str(args.upsample_smpl_subdivisions),
    ]
    parsed = parser.parse_args(argv)
    dataset = lp.extract(parsed)
    dataset.eval = True
    dataset.use_deform = not args.no_deform
    return dataset, op.extract(parsed), pp.extract(parsed)


def render_trajectories(args: argparse.Namespace) -> tuple[list[Path], list[str]]:
    """Render each requested trajectory.

    Returns the produced video paths and the camera names in rendered-frame
    order, which the enhancement step needs to pair references with frames.
    """
    import torch

    from studiorecon.config.gaussian_training import HumanOptimizationParams
    from studiorecon.data.composite_loader import load_composite_data
    from studiorecon.gaussian.deformation.deform_branch import DeformModel
    from studiorecon.gaussian.rendering.renderer_wrapper import render_full_video

    exp_name = args.experiment if args.experiment.endswith("_human") else f"{args.experiment}_human"
    iteration = _resolve_iteration(args.scene_output, exp_name, args.iteration)
    print(f"[render] Experiment {exp_name} at iteration {iteration}")

    dataset, opt, pipe = _build_params(args, exp_name)

    human_train_opt = HumanOptimizationParams()
    human_train_opt.view_dir_reg = dataset.smpl_view_dir_reg
    human_train_opt.sh_degree = dataset.human_sh_degree

    scene, _scene_gaussians, people_infos = load_composite_data(
        dataset=dataset,
        pipe=pipe,
        type="test",
        iteration=iteration,
        exp_name=exp_name,
        human_train_opt=human_train_opt,
        data_phase=2,
        human_dir="humans",
    )

    iteration_dir = Path(scene.model_path) / f"iteration_{iteration}"
    checkpoint_path = iteration_dir / "checkpoint.pth"
    print(f"[render] Loading background Gaussians: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cuda")
    scene.gaussians.restore(checkpoint["scene_gaussians"], opt)
    print(f"[render] Background Gaussians: {scene.gaussians.get_n_points} points")

    deform = None
    if dataset.use_deform and (iteration_dir / "deform.pth").is_file():
        deform = DeformModel()
        deform.load_weights(output_path=iteration_dir)
        print("[render] Loaded temporal deformation weights")
    elif dataset.use_deform:
        print(f"[render] No deform.pth in {iteration_dir}; rendering without deformation")

    background = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    # Mirrors how render_full_video orders its frames.
    cameras = list(scene.getTrainCameras()) + list(scene.getTestCameras())
    camera_fnames = [cam.fname for cam in sorted(cameras, key=lambda cam: cam.fname)]

    # Trajectory amplitudes are already expressed relative to the scene radius;
    # this multiplier only widens or tightens them.
    trajectory_scale = args.trajectory_scale if args.trajectory_scale is not None else 1.0
    print(f"[render] Scene extent {getattr(scene, 'cameras_extent', 1.0):.3f}; "
          f"trajectory scale {trajectory_scale:.3f}")

    render_root = Path(scene.model_path) / "render"
    produced: list[Path] = []
    with torch.no_grad():
        for name in args.trajectory:
            render_type, description = TRAJECTORIES[name]
            # Every novel trajectory writes the same `novel_<iter>` filename, so
            # each one gets its own directory to avoid overwriting the others.
            out_dir = render_root / name
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"[render] {name}: {description}")
            render_full_video(
                out_dir,
                scene,
                people_infos,
                pipe,
                background,
                deform,
                -1,
                deform is not None,
                iteration,
                type=render_type,
                trajectory_scale=trajectory_scale,
            )
            # save_video writes the encoded video beside the frame directory and
            # then removes the frames.
            stem = "render" if render_type == "gt" else "novel"
            source = out_dir / f"{stem}_{iteration:05d}.mp4"
            if not source.is_file():
                raise RuntimeError(f"Renderer did not produce {source}")
            final = render_root / f"{name}_{iteration:05d}.mp4"
            source.replace(final)
            produced.append(final)
            print(f"[render] Wrote {final}")

    return produced, camera_fnames


def _build_reference_sequence(scene_data: Path, fnames: list[str], dest: Path) -> Path:
    """Lay out raw frames in rendered-frame order for per-frame reference.

    The renderer walks the cameras sorted by name (`view_0_00000` ...
    `view_3_00120`), so enhancement needs one reference per rendered frame in
    exactly that order rather than a single view's frames.
    """
    if dest.exists():
        for stale in dest.iterdir():
            if stale.is_symlink() or stale.is_file():
                stale.unlink()
    dest.mkdir(parents=True, exist_ok=True)

    missing: list[str] = []
    for index, fname in enumerate(fnames):
        view, _, frame = fname.rpartition("_")
        source = None
        for suffix in (".jpg", ".png"):
            candidate = scene_data / "video" / view / f"{frame}{suffix}"
            if candidate.is_file():
                source = candidate
                break
        if source is None:
            missing.append(fname)
            continue
        link = dest / f"{index:05d}{source.suffix}"
        link.symlink_to(source.resolve())

    if missing:
        raise FileNotFoundError(
            f"No raw frame for {len(missing)} camera(s) under {scene_data / 'video'}, "
            f"first: {missing[0]}"
        )
    return dest


def enhance_rendered(
    args: argparse.Namespace, videos: list[Path], camera_fnames: list[str]
) -> list[Path]:
    """Run the recursive DiFiX enhancement over rendered videos."""
    from studiorecon.enhancement.difix_final import enhance_video

    reference_dir = _build_reference_sequence(
        args.scene_data, camera_fnames, videos[0].parent / "reference_frames"
    )
    print(f"[render] Reference frames: {len(camera_fnames)} in {reference_dir}")

    enhanced: list[Path] = []
    for video in videos:
        final = video.with_name(f"{video.stem}_enhanced.mp4")
        enhance_video(
            input_video=video,
            reference_dir=reference_dir,
            output_dir=video.parent / "enhancement" / video.stem,
            final_video=final,
            gpu=args.gpu,
            force=args.force,
            env_name=args.difix_env,
            conda_root=args.conda_root,
        )
        enhanced.append(final)
    return enhanced


def build_parser() -> argparse.ArgumentParser:
    trajectory_help = "; ".join(f"{k}: {v[1]}" for k, v in TRAJECTORIES.items())
    parser = argparse.ArgumentParser(
        prog="studiorecon.rendering.render",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--scene-data", type=Path, required=True, help="data/<scene> directory.")
    parser.add_argument("--scene-work", type=Path, required=True, help="work/<scene> directory.")
    parser.add_argument("--scene-output", type=Path, required=True, help="outputs/<scene> directory.")
    parser.add_argument("--experiment", required=True, help="Experiment name, with or without the _human suffix.")
    parser.add_argument(
        "--trajectory",
        nargs="+",
        choices=sorted(TRAJECTORIES),
        default=list(DEFAULT_TRAJECTORIES),
        help=f"Camera trajectories to render. {trajectory_help}",
    )
    parser.add_argument("--iteration", type=int, default=None, help="Iteration to load (default: latest).")
    parser.add_argument(
        "--smpl-model", type=Path, default=Path("checkpoints/smpl/SMPL_NEUTRAL.pkl")
    )
    parser.add_argument("--sh-degree", type=int, default=3)
    parser.add_argument("--upsample-smpl-subdivisions", type=int, default=1)
    parser.add_argument("--no-deform", action="store_true", help="Render without temporal deformation.")
    parser.add_argument(
        "--no-enhance",
        dest="enhance",
        action="store_false",
        help="Skip DiFiX enhancement and keep the raw Gaussian render.",
    )
    parser.set_defaults(enhance=True)
    parser.add_argument(
        "--trajectory-scale",
        type=float,
        default=None,
        help="Widen (>1) or tighten (<1) the camera-path amplitude. Default 1.0.",
    )
    parser.add_argument("--gpu", default=None, help="CUDA device for enhancement.")
    parser.add_argument(
        "--difix-env",
        default="difix",
        help="Conda environment for DiFiX enhancement (it pins older diffusers than the main env).",
    )
    parser.add_argument(
        "--conda-root",
        type=Path,
        default=None,
        help="Conda root. Without it, enhancement runs in the current environment.",
    )
    parser.add_argument("--force", action="store_true", help="Re-enhance videos that already exist.")
    parser.add_argument("--list-trajectories", action="store_true", help="Print trajectories and exit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    if argv is None:
        import sys

        argv = sys.argv[1:]
    if "--list-trajectories" in argv:
        for name, (render_type, description) in TRAJECTORIES.items():
            print(f"{name:14s} ({render_type:11s}) {description}")
        return 0

    args = parser.parse_args(argv)
    videos, camera_fnames = render_trajectories(args)

    if args.enhance:
        enhanced = enhance_rendered(args, videos, camera_fnames)
        print(f"[render] Enhanced {len(enhanced)} video(s)")
        for path in enhanced:
            print(f"  {path}")
    else:
        print("[render] Enhancement disabled; raw Gaussian renders only")
        for path in videos:
            print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
