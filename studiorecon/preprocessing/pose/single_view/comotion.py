"""Run CoMotion on a prepared single-view workspace."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


def run_comotion(view_work: Path, comotion_root: Path, gpu: int | str) -> None:
    frames_dir = view_work / "frames"
    output_dir = view_work / "comotion" / "shot_0"
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_count = len(sorted(frames_dir.glob("*.png")))
    if frame_count == 0:
        raise FileNotFoundError(f"No PNG frames found in {frames_dir}")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = f"{comotion_root}:{env.get('PYTHONPATH', '')}"
    cmd = [
        "python",
        "-m",
        "demo",
        "--input-path",
        str(frames_dir),
        "--output-dir",
        str(output_dir),
        "--start-frame",
        "0",
        "--num-frames",
        str(frame_count),
        "--skip-visualization",
    ]
    print("[comotion]", " ".join(cmd))
    result = subprocess.run(cmd, cwd=comotion_root, env=env, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"CoMotion failed with exit code {result.returncode}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view-work", type=Path, required=True)
    parser.add_argument("--comotion-root", type=Path, required=True)
    parser.add_argument("--gpu", default=0)
    args = parser.parse_args(argv)
    run_comotion(args.view_work, args.comotion_root, args.gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
