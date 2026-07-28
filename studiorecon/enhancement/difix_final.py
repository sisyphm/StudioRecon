"""Final rendered-video DiFiX enhancement used by StudioRecon.

This module intentionally exposes only the paper-used setting:
per-frame references, input injection with three previous frames, and simple
warp-quality gating. Broader DiFiX ablations live outside the release-facing
interface.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


MODEL_NAME = "nvidia/difix_ref"
DEFAULT_TIMESTEP = 180
PROMPT = "remove degradation"
DEFAULT_INPUT_INJECT_ALPHA = 0.5
INJECT_FRAMES = 3
SEED = 42


def build_recursive_command(
    input_video: Path,
    reference_dir: Path,
    output_dir: Path,
    output_video_name: str,
    device: str,
    timestep: int = DEFAULT_TIMESTEP,
    input_inject_alpha: float = DEFAULT_INPUT_INJECT_ALPHA,
    python_executable: str | None = None,
) -> list[str]:
    return [
        python_executable or sys.executable,
        "-m",
        "studiorecon.enhancement.recursive",
        "--input_video",
        str(input_video),
        "--reference_dir",
        str(reference_dir),
        "--output_dir",
        str(output_dir),
        "--output_video_name",
        output_video_name,
        "--mode",
        "3",
        "--model_name",
        MODEL_NAME,
        "--device",
        device,
        "--timestep",
        str(timestep),
        "--prompt",
        PROMPT,
        "--input_inject_alpha",
        str(input_inject_alpha),
        "--inject_frames",
        str(INJECT_FRAMES),
        "--simple_mode",
        "--seed",
        str(SEED),
    ]


def enhance_video(
    input_video: Path,
    reference_dir: Path,
    output_dir: Path,
    final_video: Path | None = None,
    gpu: str | None = None,
    timestep: int = DEFAULT_TIMESTEP,
    input_inject_alpha: float = DEFAULT_INPUT_INJECT_ALPHA,
    force: bool = False,
    dry_run: bool = False,
    env_name: str | None = None,
    conda_root: Path | None = None,
) -> Path:
    input_video = input_video.resolve()
    reference_dir = reference_dir.resolve()
    output_dir = output_dir.resolve()
    final_video = (final_video or input_video.with_name(f"{input_video.stem}_refined.mp4")).resolve()

    if not input_video.is_file():
        raise FileNotFoundError(f"Input video not found: {input_video}")
    if not reference_dir.is_dir():
        raise FileNotFoundError(f"Reference frame directory not found: {reference_dir}")
    if final_video.exists() and not force:
        print(f"[difix-final] Skip existing refined video: {final_video}")
        return final_video

    output_video_name = final_video.name
    repo_root = Path(__file__).resolve().parents[2]
    # DiFiX pins older diffusers/transformers than the main environment, so when
    # an environment is named the command is activated into it rather than
    # inheriting the caller's interpreter.
    activate = bool(env_name and conda_root)
    command = build_recursive_command(
        input_video=input_video,
        reference_dir=reference_dir,
        output_dir=output_dir,
        output_video_name=output_video_name,
        device="cuda",
        timestep=timestep,
        input_inject_alpha=input_inject_alpha,
        python_executable="python" if activate else None,
    )

    if dry_run:
        prefix = f"CUDA_VISIBLE_DEVICES={gpu} " if gpu is not None else ""
        if activate:
            prefix += f"[conda:{env_name}] "
        print(prefix + " ".join(command))
        return final_video

    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root), env.get("PYTHONPATH", "")])
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu

    print(f"[difix-final] Enhancing {input_video}")
    if activate:
        import shlex

        quoted = " ".join(shlex.quote(part) for part in command)
        shell_cmd = (
            f"source {shlex.quote(str(Path(conda_root) / 'etc/profile.d/conda.sh'))} && "
            f"conda activate {shlex.quote(str(env_name))} && {quoted}"
        )
        result = subprocess.run(["bash", "-lc", shell_cmd], cwd=repo_root, env=env, check=False)
    else:
        result = subprocess.run(command, cwd=repo_root, env=env, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"DiFiX enhancement failed ({result.returncode}): {input_video}")

    generated_video = output_dir / output_video_name
    if not generated_video.is_file():
        raise RuntimeError(f"Expected DiFiX output video was not written: {generated_video}")
    if generated_video != final_video:
        final_video.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(generated_video), str(final_video))

    manifest = {
        "stage": "final_rendered_video_enhancement",
        "method": "difix_per_frame_reference_input_injection",
        "input_video": str(input_video),
        "reference_dir": str(reference_dir),
        "output_dir": str(output_dir),
        "final_video": str(final_video),
        "model_name": MODEL_NAME,
        "timestep": timestep,
        "prompt": PROMPT,
        "mode": 3,
        "input_inject_alpha": input_inject_alpha,
        "inject_frames": INJECT_FRAMES,
        "simple_mode": True,
        "seed": SEED,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[difix-final] Wrote {final_video}")
    return final_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--final-video", type=Path, default=None)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--timestep", type=int, default=DEFAULT_TIMESTEP)
    parser.add_argument("--input-inject-alpha", type=float, default=DEFAULT_INPUT_INJECT_ALPHA)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    enhance_video(
        input_video=args.input_video,
        reference_dir=args.reference_dir,
        output_dir=args.output_dir,
        final_video=args.final_video,
        gpu=args.gpu,
        timestep=args.timestep,
        input_inject_alpha=args.input_inject_alpha,
        force=args.force,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
