"""Run GEN3C and organize generated dense-view outputs.

This preserves the behavior of the development wrapper while cleaning up the
interface and making the number of input views dynamic. The expected output is:

```
work/<scene>/composite/gen3c_output/
  segment_000.mp4
  ...
  images/gen3c_0000.png
  cameras.json
```
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np


def _descendant_pids(pid: int) -> set[int]:
    descendants: list[tuple[int, int]] = []
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat", encoding="utf-8") as f:
                    stat = f.read()
                ppid = int(stat.split(")")[1].split()[1])
                descendants.append((int(entry), ppid))
            except (FileNotFoundError, IndexError, ValueError, PermissionError):
                continue
    except OSError:
        return set()

    child_map: dict[int, list[int]] = {}
    for child, parent in descendants:
        child_map.setdefault(parent, []).append(child)

    result: set[int] = set()
    queue = [pid]
    while queue:
        current = queue.pop(0)
        for child in child_map.get(current, []):
            if child not in result:
                result.add(child)
                queue.append(child)
    return result


def _kill_process_tree(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    for pid in _descendant_pids(proc.pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.kill()
    except (ProcessLookupError, OSError):
        pass
    try:
        proc.wait(timeout=3)
    except Exception:
        pass


def _trajectory_starts(npz_path: Path) -> list[int]:
    with np.load(npz_path) as data:
        if "w2cs_key_frames" in data:
            num_key_frames = int(data["w2cs_key_frames"].shape[0])
        else:
            num_key_frames = 4
    return [idx * 120 for idx in range(num_key_frames)]


def _expected_unique_frame_count(num_segments: int, frames_per_segment: int) -> int:
    if num_segments <= 0:
        return 0
    return frames_per_segment + max(0, num_segments - 1) * (frames_per_segment - 1)


def extract_frames(output_dir: Path, trajectory_starts: list[int], frames_per_segment: int) -> int:
    import cv2

    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    total = 0

    for segment_idx, start_idx in enumerate(trajectory_starts):
        video_path = output_dir / f"segment_{start_idx:03d}.mp4"
        if not video_path.exists():
            print(f"[gen3c] warning: missing video {video_path}")
            continue

        cap = cv2.VideoCapture(str(video_path))
        frame_idx = 0
        saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if segment_idx > 0 and frame_idx == 0:
                frame_idx += 1
                continue
            global_idx = start_idx + frame_idx
            cv2.imwrite(str(images_dir / f"gen3c_{global_idx:04d}.png"), frame)
            frame_idx += 1
            saved += 1
            total += 1
        cap.release()
        print(f"[gen3c] extracted {saved} frames from {video_path.name}")

    expected = _expected_unique_frame_count(len(trajectory_starts), frames_per_segment)
    print(f"[gen3c] extracted {total} unique frames, expected {expected}")
    return total


def write_cameras_json(npz_path: Path, output_dir: Path) -> Path:
    with np.load(npz_path) as data:
        w2cs_all = data["w2cs_all"]
        Ks_all = data["Ks_all"]

        cameras = {}
        for idx, (w2c, intrinsic) in enumerate(zip(w2cs_all, Ks_all)):
            c2w = np.linalg.inv(w2c)
            cameras[f"gen3c_{idx:04d}"] = {
                "rotation": c2w[:3, :3].tolist(),
                "translation": c2w[:3, 3].tolist(),
                "intrinsic": intrinsic.tolist(),
                "width": int(intrinsic[0, 2] * 2),
                "height": int(intrinsic[1, 2] * 2),
            }

    path = output_dir / "cameras.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(cameras, f, indent=2)
    print(f"[gen3c] wrote {path}")
    return path


def _gpu_groups(gpus: str, num_segments: int) -> list[list[str]]:
    gpu_list = [gpu.strip() for gpu in gpus.split(",") if gpu.strip()]
    if not gpu_list:
        raise ValueError("At least one GPU id is required")

    num_parallel = min(num_segments, len(gpu_list))
    gpus_per_group = max(1, len(gpu_list) // num_parallel)
    groups = []
    for group_idx in range(num_parallel):
        start = group_idx * gpus_per_group
        end = start + gpus_per_group
        groups.append(gpu_list[start:end])
    return groups


def _segment_command(
    npz_path: Path,
    checkpoint_dir: Path,
    output_dir: Path,
    start_idx: int,
    frames_per_segment: int,
    guidance_scale: float,
    num_gpus: int,
    master_port: int,
    num_views: int,
) -> list[str]:
    segment_script = Path(__file__).with_name("gen3c_segment.py")
    return [
        "torchrun",
        f"--nproc_per_node={num_gpus}",
        f"--master_port={master_port}",
        str(segment_script),
        "--npz_path",
        str(npz_path.resolve()),
        "--trajectory_path",
        str(npz_path.resolve()),
        "--checkpoint_dir",
        str(checkpoint_dir.resolve()),
        "--video_save_folder",
        str(output_dir.resolve()),
        "--video_save_name",
        f"segment_{start_idx:03d}",
        "--num_video_frames",
        str(frames_per_segment),
        "--guidance",
        str(guidance_scale),
        "--num_gpus",
        str(num_gpus),
        "--num_views",
        str(num_views),
        "--top_k_views",
        "2",
        "--disable_prompt_upsampler",
        "--disable_guardrail",
        "--disable_prompt_encoder",
        "--sequential_view_processing",
        "--trajectory_start_idx",
        str(start_idx),
    ]


def run_gen3c(
    composite_path: Path,
    gen3c_root: Path,
    checkpoint_dir: Path,
    gpus: str,
    frames_per_segment: int = 121,
    guidance_scale: float = 1.0,
    master_port: int = 29501,
) -> None:
    npz_path = composite_path / "gen3c_input.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"GEN3C input not found: {npz_path}")
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"GEN3C checkpoint directory not found: {checkpoint_dir}")

    output_dir = composite_path / "gen3c_output"
    output_dir.mkdir(parents=True, exist_ok=True)
    starts = _trajectory_starts(npz_path)
    with np.load(npz_path) as data:
        num_views = int(data["w2cs_key_frames"].shape[0])
    groups = _gpu_groups(gpus, len(starts))
    active: list[subprocess.Popen] = []
    failed: list[int] = []

    print("[gen3c] configuration")
    print(f"  input: {npz_path}")
    print(f"  gen3c_root: {gen3c_root}")
    print(f"  checkpoints: {checkpoint_dir}")
    print(f"  output: {output_dir}")
    print(f"  trajectory starts: {starts}")

    try:
        for batch_start in range(0, len(starts), len(groups)):
            batch = starts[batch_start : batch_start + len(groups)]
            processes: list[tuple[int, subprocess.Popen, object]] = []

            for local_idx, start_idx in enumerate(batch):
                group = groups[local_idx]
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = ",".join(group)
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                env["CUDA_HOME"] = env.get("CONDA_PREFIX", "")
                repo_root = Path(__file__).resolve().parents[2]
                env["PYTHONPATH"] = os.pathsep.join([str(repo_root), str(gen3c_root), env.get("PYTHONPATH", "")])
                cmd = _segment_command(
                    npz_path=npz_path,
                    checkpoint_dir=checkpoint_dir,
                    output_dir=output_dir,
                    start_idx=start_idx,
                    frames_per_segment=frames_per_segment,
                    guidance_scale=guidance_scale,
                    num_gpus=len(group),
                    master_port=master_port + local_idx,
                    num_views=num_views,
                )
                log_path = output_dir / f"segment_{start_idx:03d}.log"
                log_file = log_path.open("w", encoding="utf-8")
                print(f"[gen3c] launching segment {start_idx} on GPUs {','.join(group)}; log={log_path}")
                proc = subprocess.Popen(
                    cmd,
                    cwd=gen3c_root,
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                active.append(proc)
                processes.append((start_idx, proc, log_file))

            for start_idx, proc, log_file in processes:
                returncode = proc.wait()
                log_file.close()
                active.remove(proc)
                if returncode != 0:
                    failed.append(start_idx)
                    print(f"[gen3c] segment {start_idx} failed with exit code {returncode}")
                else:
                    print(f"[gen3c] segment {start_idx} complete")
    except KeyboardInterrupt:
        print(f"[gen3c] interrupted; killing {len(active)} active processes")
        for proc in active:
            _kill_process_tree(proc)
        time.sleep(2)
        raise

    if failed:
        raise RuntimeError(f"GEN3C failed for segments: {failed}")

    extract_frames(output_dir, starts, frames_per_segment)
    write_cameras_json(npz_path, output_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composite-path", "--composite_path", type=Path, required=True)
    parser.add_argument("--gen3c-root", "--gen3c_root", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", "--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--gpus", "--gpu-ids", "--gpu_ids", dest="gpus", default="0")
    parser.add_argument("--num-video-frames", "--num_video_frames", dest="num_video_frames", type=int, default=121)
    parser.add_argument("--guidance-scale", "--guidance_scale", dest="guidance_scale", type=float, default=1.0)
    parser.add_argument("--master-port", "--master_port", dest="master_port", type=int, default=29501)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_gen3c(
        composite_path=args.composite_path,
        gen3c_root=args.gen3c_root,
        checkpoint_dir=args.checkpoint_dir,
        gpus=args.gpus,
        frames_per_segment=args.num_video_frames,
        guidance_scale=args.guidance_scale,
        master_port=args.master_port,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
