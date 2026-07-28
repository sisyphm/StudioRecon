"""Convert a published raw dataset into the StudioRecon scene layout.

The pipeline consumes undistorted, fixed-resolution frames:

```text
data/<scene>/video/view_0 .. view_3   training views
data/<scene>/video/view_4 ...         held-out evaluation views (optional)
```

This module produces that layout from the raw EgoHumans, Harmony4D, Mobile
Stage, and SelfCap releases. Example:

```bash
python -m studiorecon.datasets.prepare \
  --scene 001_legoassemble \
  --source /path/to/egohumans/001_legoassemble \
  --output data/eval/001_legoassemble
```
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from studiorecon.datasets.cameras import (
    CameraCalibration,
    build_undistort_maps,
    parse_colmap_camera_ids,
    parse_colmap_cameras,
    parse_intri_yml,
)
from studiorecon.datasets.scenes import (
    DATASETS,
    FISHEYE_DATASETS,
    SCENES,
    SceneSpec,
    get_scene,
)


DEFAULT_TARGET_SIZE = (1280, 704)
DEFAULT_MAX_FRAMES = 121
JPEG_QUALITY = 95
IMAGE_SUFFIXES = (".jpg", ".png")


@dataclass(frozen=True, slots=True)
class ViewPlan:
    """One output view: where its frames come from and how to rectify them."""

    view_index: int
    camera_name: str
    source_dir: Path
    calibration: CameraCalibration
    training_view: bool


def _list_frames(directory: Path, max_frames: int | None) -> list[Path]:
    """Select the raw frame sequence from a camera directory.

    Published scene directories sometimes also contain intermediate artifacts
    written alongside the raw frames. In the EgoHumans release, for example, a
    camera directory holds 601 raw `00001.jpg` frames next to 121 already
    undistorted `0.png` outputs, and `0.png` sorts first lexicographically.

    Only numerically named files are considered, the extension with the most
    such files wins, and the result is ordered numerically rather than
    lexicographically so that variable-width names (`9.jpg` before `10.jpg`)
    stay in capture order.
    """
    by_suffix: dict[str, list[Path]] = {}
    for path in directory.iterdir():
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.stem.isdigit():
            continue
        by_suffix.setdefault(path.suffix.lower(), []).append(path)
    if not by_suffix:
        return []

    frames = sorted(max(by_suffix.values(), key=len), key=lambda p: int(p.stem))
    return frames[:max_frames] if max_frames else frames


def _process_frame(
    src: Path,
    dst: Path,
    map1: np.ndarray,
    map2: np.ndarray,
    target_size: tuple[int, int],
    interpolation: int,
) -> bool:
    """Undistort, resize, and write one frame."""
    import cv2

    image = cv2.imread(str(src))
    if image is None:
        return False
    undistorted = cv2.remap(image, map1, map2, cv2.INTER_LINEAR)
    resized = cv2.resize(undistorted, target_size, interpolation=interpolation)
    return bool(cv2.imwrite(str(dst), resized, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]))


def _render_view(
    plan: ViewPlan,
    video_dir: Path,
    target_size: tuple[int, int],
    max_frames: int | None,
    workers: int,
) -> int:
    import cv2

    frames = _list_frames(plan.source_dir, max_frames)
    if not frames:
        raise FileNotFoundError(f"No frames found in {plan.source_dir}")

    probe = cv2.imread(str(frames[0]))
    if probe is None:
        raise OSError(f"Cannot read {frames[0]}")
    source_size = (probe.shape[1], probe.shape[0])

    calib = plan.calibration
    if calib.width and calib.height and (calib.width, calib.height) != source_size:
        raise ValueError(
            f"view_{plan.view_index} ({plan.camera_name}): calibration is "
            f"{calib.width}x{calib.height} but images are {source_size[0]}x{source_size[1]}"
        )

    map1, map2 = build_undistort_maps(
        calib, source_size, training_view=plan.training_view
    )

    # Downscale filter matches how each dataset family's inputs were produced.
    interpolation = cv2.INTER_LINEAR if calib.fisheye else cv2.INTER_AREA

    out_dir = video_dir / f"view_{plan.view_index}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [(src, out_dir / f"{i:05d}.jpg") for i, src in enumerate(frames)]

    # Threads rather than processes: the OpenCV calls below release the GIL, so
    # threads parallelize just as well while avoiding both the pickling of the
    # large remap arrays and the fork-with-OpenCV-threads deadlock that a
    # process pool hits on some scenes.
    if workers > 1 and len(pairs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            written = sum(
                pool.map(
                    lambda p: _process_frame(p[0], p[1], map1, map2, target_size, interpolation),
                    pairs,
                )
            )
    else:
        written = sum(
            _process_frame(src, dst, map1, map2, target_size, interpolation) for src, dst in pairs
        )

    kind = "train" if plan.training_view else "eval "
    print(f"  view_{plan.view_index:<2d} [{kind}] {plan.camera_name:8s} {written}/{len(pairs)} frames")
    return written


def _fisheye_plans(
    spec: SceneSpec, source: Path, include_eval: bool
) -> list[ViewPlan]:
    colmap_dir = source / "colmap" / "workplace"
    cameras = parse_colmap_cameras(colmap_dir / "cameras.txt")
    cam_ids = parse_colmap_camera_ids(colmap_dir / "images.txt")

    def calib_for(cam: str) -> CameraCalibration:
        if cam not in cam_ids:
            raise KeyError(f"Camera {cam} not present in {colmap_dir / 'images.txt'}")
        camera_id = cam_ids[cam]
        if camera_id not in cameras:
            raise KeyError(f"Camera id {camera_id} for {cam} missing from cameras.txt")
        return cameras[camera_id]

    plans = [
        ViewPlan(i, cam, source / cam / "images", calib_for(cam), True)
        for i, cam in enumerate(spec.training_cams)
    ]
    if not include_eval:
        return plans

    exo_dir = source / "exo"
    if exo_dir.is_dir():
        eval_cams = sorted(
            d.name for d in exo_dir.iterdir() if d.is_dir() and d.name.startswith("cam")
        )
        for offset, cam in enumerate(eval_cams):
            plans.append(
                ViewPlan(4 + offset, cam, exo_dir / cam / "images", calib_for(cam), False)
            )
    return plans


def _calibration_key(cameras: dict[str, CameraCalibration], cam: str) -> str | None:
    """Match a camera directory name to its `intri.yml` key.

    Mobile Stage names both identically (`04`), while SelfCap uses two-digit
    directories against four-digit calibration keys (`00` -> `0000`).
    """
    if cam in cameras:
        return cam
    if cam.isdigit():
        for width in (4, 3, 2, 1):
            candidate = f"{int(cam):0{width}d}"
            if candidate in cameras:
                return candidate
    return None


def _pinhole_plans(
    spec: SceneSpec, source: Path, calib_dir: Path | None, include_eval: bool
) -> list[ViewPlan]:
    intri_path = (calib_dir or source) / "optimized" / "intri.yml"
    if not intri_path.exists():
        raise FileNotFoundError(
            f"intri.yml not found at {intri_path}. SelfCap keeps calibration in a "
            f"sibling directory; pass --calib-dir."
        )
    cameras = parse_intri_yml(intri_path)

    def calib_for(cam: str) -> CameraCalibration:
        key = _calibration_key(cameras, cam)
        if key is None:
            raise KeyError(
                f"Camera {cam} not present in {intri_path} "
                f"(available: {', '.join(sorted(cameras)[:8])}...)"
            )
        return cameras[key]

    plans = [
        ViewPlan(i, cam, source / cam, calib_for(cam), True)
        for i, cam in enumerate(spec.training_cams)
    ]
    if not include_eval:
        return plans

    images_dir = source / "images"
    if images_dir.is_dir():
        eval_cams = sorted(
            d.name
            for d in images_dir.iterdir()
            if d.is_dir() and _calibration_key(cameras, d.name) is not None
        )
        for offset, cam in enumerate(eval_cams):
            plans.append(ViewPlan(4 + offset, cam, images_dir / cam, calib_for(cam), False))
    return plans


def prepare_scene(
    scene: str,
    source: Path,
    output: Path,
    *,
    calib_dir: Path | None = None,
    training_cams: tuple[str, ...] | None = None,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    max_frames: int | None = DEFAULT_MAX_FRAMES,
    include_eval: bool = True,
    workers: int = 8,
) -> dict:
    """Ingest one raw scene into `output/video/view_*`, returning a summary."""
    spec = get_scene(scene)
    if training_cams:
        spec = SceneSpec(spec.dataset, tuple(training_cams), spec.source_subpath)

    if spec.dataset in FISHEYE_DATASETS:
        plans = _fisheye_plans(spec, source, include_eval)
    else:
        plans = _pinhole_plans(spec, source, calib_dir, include_eval)

    video_dir = output / "video"
    video_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{spec.dataset}] {scene}: {len(plans)} views -> {video_dir}")
    eval_mapping: dict[str, dict] = {}
    eval_indices: list[int] = []
    for plan in plans:
        _render_view(plan, video_dir, target_size, max_frames, workers)
        if not plan.training_view:
            eval_indices.append(plan.view_index)
            eval_mapping[str(plan.view_index)] = {
                "cam_name": plan.camera_name,
                "cam_id": plan.calibration.camera_id,
            }

    summary = {
        "scene": scene,
        "dataset": spec.dataset,
        "training_cams": list(spec.training_cams),
        "train_views": [p.view_index for p in plans if p.training_view],
        "eval_views": eval_indices,
        "eval_view_mapping": eval_mapping,
        "target_size": list(target_size),
        "max_frames": max_frames,
    }
    (output / "eval_view_mapping.json").write_text(
        json.dumps(eval_mapping, indent=2), encoding="utf-8"
    )
    (output / "eval_views.txt").write_text(
        ",".join(str(v) for v in eval_indices), encoding="utf-8"
    )
    (output / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="studiorecon.datasets.prepare",
        description="Convert a raw dataset scene into the StudioRecon input layout.",
    )
    parser.add_argument("--scene", choices=sorted(SCENES), help="Registered scene name.")
    parser.add_argument("--source", type=Path, help="Raw scene directory.")
    parser.add_argument("--output", type=Path, help="Target data/<scene> directory.")
    parser.add_argument(
        "--calib-dir", type=Path, default=None, help="Calibration root when it is not --source (SelfCap)."
    )
    parser.add_argument(
        "--training-cams", nargs="+", default=None, help="Override the registered training cameras."
    )
    parser.add_argument("--target-size", type=int, nargs=2, default=list(DEFAULT_TARGET_SIZE))
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument(
        "--no-eval-views", action="store_true", help="Prepare only the four training views."
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--list-scenes", action="store_true", help="Print the scene registry and exit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_scenes:
        for name in sorted(SCENES):
            spec = SCENES[name]
            print(f"{name:20s} {spec.dataset:12s} {','.join(spec.training_cams)}")
        return 0

    missing = [n for n in ("scene", "source", "output") if getattr(args, n) is None]
    if missing:
        parser.error("the following arguments are required: " + ", ".join(f"--{n}" for n in missing))

    summary = prepare_scene(
        args.scene,
        args.source,
        args.output,
        calib_dir=args.calib_dir,
        training_cams=tuple(args.training_cams) if args.training_cams else None,
        target_size=(args.target_size[0], args.target_size[1]),
        max_frames=args.max_frames or None,
        include_eval=not args.no_eval_views,
        workers=args.workers,
    )
    print(
        f"done: train_views={summary['train_views']} eval_views={summary['eval_views']} "
        f"-> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["prepare_scene", "main", "DATASETS"]
