"""Build the composite workspace used by Pi3, GEN3C, pose, and training.

This step only copies artifacts that are consumed by the default StudioRecon
flow:

```
work/<scene>/composite/
  images/
  human_masks/
```
"""

from __future__ import annotations

import shutil
from pathlib import Path

from studiorecon.config.paths import ResolvedPaths
from studiorecon.config.schema import StudioReconConfig


IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def _image_files(path: Path) -> list[Path]:
    files: list[Path] = []
    for ext in IMAGE_EXTS:
        files.extend(path.glob(f"*{ext}"))
        files.extend(path.glob(f"*{ext.upper()}"))
    return sorted(files)


def _copy_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_view_frames(
    video_dir: Path,
    composite_images: Path,
    view_idx: int,
    first_frame_only: bool = False,
) -> int:
    view_name = f"view_{view_idx}"
    view_dir = video_dir / view_name
    if not view_dir.exists():
        return 0

    files = _image_files(view_dir)
    if first_frame_only:
        files = files[:1]

    for src in files:
        dst = composite_images / f"{view_name}_{src.stem}{src.suffix.lower()}"
        _copy_image(src, dst)
    return len(files)


def _copy_view_auxiliary(
    source_dir: Path,
    output_dir: Path,
    view_name: str,
    suffix: str | None = ".png",
) -> int:
    if not source_dir.exists():
        return 0
    count = 0
    for src in _image_files(source_dir):
        output_suffix = src.suffix.lower() if suffix is None else suffix
        dst = output_dir / f"{view_name}_{src.stem}{output_suffix}"
        _copy_image(src, dst)
        count += 1
    return count


def prepare_composite(config: StudioReconConfig, paths: ResolvedPaths) -> None:
    composite = paths.composite_dir
    composite_images = composite / "images"
    human_masks = composite / "human_masks"

    for directory in [
        composite_images,
        human_masks,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    eval_views = list(config.scene.eval_views)
    all_views = [*config.scene.train_views, *eval_views]

    print("[composite] Copying synchronized frames")
    for view_idx in all_views:
        copied = _copy_view_frames(
            paths.video_dir,
            composite_images,
            view_idx,
            first_frame_only=view_idx in eval_views,
        )
        label = "eval frame" if view_idx in eval_views else "training frames"
        print(f"  view_{view_idx}: {copied} {label}")

    print("[composite] Copying human masks")
    for view_idx in config.scene.train_views:
        view_name = f"view_{view_idx}"
        mask_source = paths.masks_dir / view_name
        copied = _copy_view_auxiliary(mask_source, human_masks, view_name)
        print(f"  {view_name}: {copied} masks")
