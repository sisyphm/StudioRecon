"""Prepare one view workspace for CoMotion/DWPose/SAM pose fitting."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2


IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def _image_files(path: Path) -> list[Path]:
    files: list[Path] = []
    for ext in IMAGE_EXTS:
        files.extend(path.glob(f"*{ext}"))
        files.extend(path.glob(f"*{ext.upper()}"))
    return sorted(files)


def _write_png(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read image: {src}")
    cv2.imwrite(str(dst), image)


def prepare_single_view(scene_data: Path, scene_work: Path, view: str, clean: bool = True) -> Path:
    composite = scene_work / "composite"
    view_work = scene_work / "pose" / "per_view" / view
    frames_dir = view_work / "frames"
    masks_dir = view_work / "human_masks"

    if clean:
        shutil.rmtree(frames_dir, ignore_errors=True)
        shutil.rmtree(masks_dir, ignore_errors=True)

    frames_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    frame_count = 0
    for src in _image_files(composite / "images"):
        if not src.stem.startswith(f"{view}_"):
            continue
        _write_png(src, frames_dir / f"{src.stem}.png")
        frame_count += 1

    mask_count = 0
    for src in _image_files(composite / "human_masks"):
        if not src.stem.startswith(f"{view}_"):
            continue
        _write_png(src, masks_dir / f"{src.stem}.png")
        mask_count += 1

    if frame_count == 0:
        raise FileNotFoundError(f"No composite frames found for {view} in {composite / 'images'}")
    if mask_count == 0:
        raise FileNotFoundError(f"No composite masks found for {view} in {composite / 'human_masks'}")

    (view_work / "shot_change.log").write_text("", encoding="utf-8")
    print(f"[prepare] {view}: {frame_count} frames, {mask_count} masks -> {view_work}")
    return view_work


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-data", type=Path, required=True)
    parser.add_argument("--scene-work", type=Path, required=True)
    parser.add_argument("--view", required=True)
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args(argv)
    prepare_single_view(args.scene_data, args.scene_work, args.view, clean=not args.no_clean)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
