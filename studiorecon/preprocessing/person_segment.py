"""Generate per-human masks using SAM point prompts from merged keypoints."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm


class PersonSegmenter:
    def __init__(self, checkpoint: Path, gpu_id: int):
        from segment_anything import SamPredictor, build_sam

        self.device = f"cuda:{gpu_id}"
        self.model = SamPredictor(build_sam(checkpoint=str(checkpoint)).to(self.device))

    def __call__(self, image: np.ndarray, joints: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.model.set_image(rgb)
        masks, _, _ = self.model.predict(point_coords=joints, point_labels=np.ones(joints.shape[0]))
        return (masks.sum(axis=0) > 0).astype(np.uint8) * 255


def _load_images(paths: list[Path], flags: int = cv2.IMREAD_UNCHANGED) -> dict[str, np.ndarray]:
    loaded = {}
    for path in paths:
        image = cv2.imread(str(path), flags)
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        loaded[path.stem] = image
    return loaded


def _process_batch(
    images: list[Path],
    masks: list[Path],
    merged_result: dict,
    checkpoint: Path,
    output_dir: Path,
    gpu_id: int,
    gpu_label: str,
) -> None:
    segmenter = PersonSegmenter(checkpoint, gpu_id)
    image_dict = _load_images(images)
    overall_masks = _load_images(masks)

    for shot_id, shot_result in merged_result.items():
        for pnum, track_result in shot_result.items():
            for fname, frame_result in tqdm(track_result.items(), desc=f"SAM GPU {gpu_label} human {pnum}"):
                if fname not in image_dict or fname not in overall_masks or "body" not in frame_result:
                    continue

                x, y, w, h = frame_result["bbox"]
                points = []
                for joint in frame_result["body"]:
                    if joint.isnan().all():
                        continue
                    if x <= joint[0] <= x + w and y <= joint[1] <= y + h:
                        points.append(joint[:2].detach().cpu().numpy())

                image = image_dict[fname]
                overall_mask = (overall_masks[fname] / 255).astype(np.uint8)
                if overall_mask.ndim == 3:
                    overall_mask = overall_mask[:, :, 0]

                if points:
                    mask = segmenter(image, np.asarray(points))
                else:
                    mask = np.zeros(image.shape[:2], dtype=np.uint8)

                mask = mask * overall_mask
                save_path = output_dir / f"{shot_id:03d}_{pnum:03d}" / f"{fname}.png"
                save_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(save_path), mask)


def run(data_dir: Path, sam_checkpoint_path: Path, gpus: str) -> None:
    image_list = sorted((data_dir / "frames").glob("*.png")) + sorted((data_dir / "frames").glob("*.jpg"))
    mask_list = sorted((data_dir / "human_masks").glob("*.png")) + sorted((data_dir / "human_masks").glob("*.jpg"))
    merged_path = data_dir / "merged_result.pkl"
    if not merged_path.exists():
        raise FileNotFoundError(merged_path)

    with merged_path.open("rb") as f:
        merged_result = pickle.load(f)

    output_dir = data_dir / "personal_masks"
    for shot_id, shot_result in merged_result.items():
        for pnum in shot_result.keys():
            (output_dir / f"{shot_id:03d}_{pnum:03d}").mkdir(parents=True, exist_ok=True)

    gpu_labels = [x.strip() for x in gpus.split(",") if x.strip()]
    batch_size = len(image_list) // len(gpu_labels) + (1 if len(image_list) % len(gpu_labels) else 0)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(gpu_labels), mp_context=ctx) as executor:
        futures = []
        for local_gpu_id, gpu_label in enumerate(gpu_labels):
            start = local_gpu_id * batch_size
            end = min((local_gpu_id + 1) * batch_size, len(image_list))
            futures.append(
                executor.submit(
                    _process_batch,
                    image_list[start:end],
                    mask_list[start:end],
                    merged_result,
                    sam_checkpoint_path,
                    output_dir,
                    local_gpu_id,
                    gpu_label,
                )
            )
        for future in futures:
            future.result()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", "--data_dir", type=Path, required=True)
    parser.add_argument("--sam-checkpoint-path", "--sam_checkpoint_path", type=Path, required=True)
    parser.add_argument("--gpus", required=True)
    args = parser.parse_args(argv)
    run(args.data_dir, args.sam_checkpoint_path, args.gpus)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
