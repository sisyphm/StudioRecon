"""Run DWPose on CoMotion track boxes and human masks."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from studiorecon.utils.image_ops import crop_square


def _load_controlnet_aux():
    from controlnet_aux import DWposeDetector
    from controlnet_aux.dwpose import util as dw_util
    from controlnet_aux.util import HWC3, resize_image

    return DWposeDetector, dw_util, HWC3, resize_image


class DWPoseWrapper:
    def __init__(
        self,
        model,
        body_threshold: float = 0.3,
        conf_threshold: float = 0.5,
        boundary_weight: float = 1.0,
        boundary_length: float = 0.1,
    ):
        _, self.dw_util, self.HWC3, self.resize_image = _load_controlnet_aux()
        self.model = model
        self.body_threshold = body_threshold
        self.conf_threshold = conf_threshold
        self.boundary_weight = boundary_weight
        self.boundary_length = boundary_length

    def __call__(self, image: Image.Image, mask: Image.Image, bbox=None, detect_resolution: int = 512):
        input_img = cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        input_mask = (np.asarray(mask, dtype=np.float32) / 255.0).astype(np.uint8)
        input_img = self.HWC3(input_img)
        raw_input_img = input_img
        raw_h, raw_w = input_img.shape[:2]

        new_bbox = None
        pose_h, pose_w = raw_h, raw_w
        if bbox is not None:
            input_img, new_bbox = crop_square(input_img, bbox, rescale=1.1, resize=-1, return_bbox=True)
            pose_w, pose_h = new_bbox[-2], new_bbox[-1]

        input_img = self.resize_image(input_img, detect_resolution)
        with torch.no_grad():
            candidate, confidence = self.model.pose_estimation(input_img)

        num_people, _, locs = candidate.shape
        candidate[..., 0] /= float(detect_resolution)
        candidate[..., 1] /= float(detect_resolution)

        body = candidate[:, :18].copy().reshape(18 * num_people, locs)
        body_score = np.copy(confidence[:, :18])
        for i in range(len(body_score)):
            for j in range(len(body_score[i])):
                x, y = candidate[i][j][:2]
                if (
                    x < self.boundary_length
                    or x > 1 - self.boundary_length
                    or y < self.boundary_length
                    or y > 1 - self.boundary_length
                ):
                    body_score[i][j] *= self.boundary_weight
                    confidence[i][j] *= self.boundary_weight
                body_score[i][j] = int(18 * i + j) if body_score[i][j] > self.body_threshold else -1

        candidate[confidence < self.conf_threshold] = -1

        pose = {
            "bodies": {"candidate": body, "score": body_score},
            "hands": np.vstack([candidate[:, 92:113], candidate[:, 113:]]),
            "faces": candidate[:, 24:92],
        }
        detected_map = self.HWC3(self._draw_pose(pose, pose_h, pose_w))

        if bbox is not None and new_bbox is not None:
            detected_map = self._paste_to_original(detected_map, raw_input_img.shape, new_bbox)
        else:
            detected_map = cv2.resize(detected_map, (raw_w, raw_h), interpolation=cv2.INTER_LINEAR)

        pose_mask = detected_map.sum(-1) > 0
        detected_map = raw_input_img[..., ::-1] * (1 - pose_mask[..., None]) + detected_map * pose_mask[..., None]
        detected_map = detected_map.astype(np.uint8)

        body_list, left_hand_list, right_hand_list, face_list = [], [], [], []
        for cand, conf in zip(candidate, confidence):
            body_list.append(self._filter_out_mask(self._resize_to_bbox(cand[:24], conf[:24], new_bbox), input_mask))
            left_hand_list.append(self._filter_out_mask(self._resize_to_bbox(cand[92:113], conf[92:113], new_bbox), input_mask))
            right_hand_list.append(self._filter_out_mask(self._resize_to_bbox(cand[113:], conf[113:], new_bbox), input_mask))
            face_list.append(self._filter_out_mask(self._resize_to_bbox(cand[24:92], conf[24:92], new_bbox), input_mask))

        return Image.fromarray(detected_map.astype(np.uint8)), {
            "body": torch.stack([torch.tensor(x, dtype=torch.float32) for x in body_list]),
            "left_hand": torch.stack([torch.tensor(x, dtype=torch.float32) for x in left_hand_list]),
            "right_hand": torch.stack([torch.tensor(x, dtype=torch.float32) for x in right_hand_list]),
            "face": torch.stack([torch.tensor(x, dtype=torch.float32) for x in face_list]),
        }

    def _draw_pose(self, pose, h: int, w: int):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas = self.dw_util.draw_bodypose(canvas, pose["bodies"]["candidate"], pose["bodies"]["score"])
        canvas = self.dw_util.draw_handpose(canvas, pose["hands"])
        canvas = self.dw_util.draw_facepose(canvas, pose["faces"])
        return canvas

    @staticmethod
    def _paste_to_original(detected_map, raw_shape, bbox):
        raw_h, raw_w = raw_shape[:2]
        x, y, w, h = bbox
        canvas = np.zeros(raw_shape, dtype=np.uint8)
        if x + w > raw_w:
            w = raw_w - x - 1
            detected_map = detected_map[:, :w]
        if y + h > raw_h:
            h = raw_h - y - 1
            detected_map = detected_map[:h]
        if x < 0:
            detected_map = detected_map[:, -x:]
            w += x
            x = 0
        if y < 0:
            detected_map = detected_map[-y:]
            h += y
            y = 0
        canvas[y : y + h, x : x + w] = detected_map[:h, :w]
        return canvas

    @staticmethod
    def _resize_to_bbox(pose_set, score_set, bbox):
        joints = []
        is_bbox = bbox is not None
        for point, score in zip(pose_set, score_set):
            if point[0] < 0 and point[1] < 0:
                joints.append([np.nan, np.nan, np.nan])
                continue
            x, y = float(point[0]), float(point[1])
            if is_bbox:
                bx, by, bw, bh = bbox
                x = x * bw + bx
                y = y * bh + by
            joints.append([x, y, float(score)])
        return joints

    @staticmethod
    def _filter_out_mask(joints, mask):
        h, w = mask.shape[:2]
        filtered = []
        for joint in joints:
            if np.isnan(joint).all():
                filtered.append(joint)
                continue
            x = min(max(int(joint[0]), 0), w - 1)
            y = min(max(int(joint[1]), 0), h - 1)
            filtered.append(joint if mask[y, x].all() else [np.nan, np.nan, np.nan])
        return filtered


def _process_batch(
    args,
    image_paths: list[Path],
    mask_paths: list[Path],
    comotion_result: dict,
    output_dir: Path,
    gpu_id: int,
    gpu_label: str,
) -> dict:
    device = f"cuda:{gpu_id}"
    DWposeDetector, _, _, _ = _load_controlnet_aux()
    pose_model = DWposeDetector(
        det_ckpt="https://download.openmmlab.com/mmdetection/v2.0/yolox/yolox_l_8x8_300e_coco/yolox_l_8x8_300e_coco_20211126_140236-d3bd2b23.pth",
        pose_ckpt="https://huggingface.co/wanghaofan/dw-ll_ucoco_384/resolve/main/dw-ll_ucoco_384.pth",
        device=device,
    )
    wrapper = DWPoseWrapper(
        pose_model,
        body_threshold=args.body_threshold,
        conf_threshold=args.conf_threshold,
        boundary_weight=args.boundary_weight,
        boundary_length=args.boundary_length,
    )

    track_boxes = {}
    output = {}
    for shot_id, shot_result in comotion_result.items():
        track_boxes[shot_id] = {}
        output[shot_id] = {}
        for pnum, person_result in shot_result.items():
            track_boxes[shot_id][pnum] = {fname: frame["bbox"] for fname, frame in person_result.items()}
            output[shot_id][pnum] = {}

    for image_path, mask_path in tqdm(list(zip(image_paths, mask_paths)), desc=f"DWPose GPU {gpu_label}"):
        fname = image_path.stem
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("RGB")
        for shot_id, shot_boxes in track_boxes.items():
            for pnum, person_boxes in shot_boxes.items():
                if fname not in person_boxes:
                    continue
                image_with_pose, poses = wrapper(image, mask, person_boxes[fname])
                output[shot_id][pnum][fname] = poses
                if args.visualize:
                    vis_dir = output_dir / f"{shot_id:03d}_{pnum:03d}"
                    vis_dir.mkdir(parents=True, exist_ok=True)
                    image_with_pose.save(vis_dir / image_path.name)

    return output


def run(args) -> None:
    data_dir = Path(args.data_dir)
    image_paths = sorted((data_dir / "frames").glob("*.png")) + sorted((data_dir / "frames").glob("*.jpg"))
    mask_paths = sorted((data_dir / "human_masks").glob("*.png")) + sorted((data_dir / "human_masks").glob("*.jpg"))
    with (data_dir / "comotion" / "comotion_result.pkl").open("rb") as f:
        comotion_result = pickle.load(f)

    output_dir = data_dir / "dwpose"
    shutil.rmtree(output_dir, ignore_errors=True)
    for shot_id, shot_result in comotion_result.items():
        for pnum in shot_result.keys():
            (output_dir / f"{shot_id:03d}_{pnum:03d}").mkdir(parents=True, exist_ok=True)

    gpu_labels = [x.strip() for x in args.gpus.split(",") if x.strip()]
    batch_size = len(image_paths) // len(gpu_labels) + (1 if len(image_paths) % len(gpu_labels) else 0)
    ctx = mp.get_context("spawn")
    outputs = []
    with ProcessPoolExecutor(max_workers=len(gpu_labels), mp_context=ctx) as executor:
        futures = []
        for local_gpu_id, gpu_label in enumerate(gpu_labels):
            start = local_gpu_id * batch_size
            end = min((local_gpu_id + 1) * batch_size, len(image_paths))
            futures.append(
                executor.submit(
                    _process_batch,
                    args,
                    image_paths[start:end],
                    mask_paths[start:end],
                    comotion_result,
                    output_dir,
                    local_gpu_id,
                    gpu_label,
                )
            )
        outputs = [future.result() for future in futures]

    merged = {shot_id: {pnum: {} for pnum in shot_result.keys()} for shot_id, shot_result in comotion_result.items()}
    for partial in outputs:
        for shot_id, shot_result in partial.items():
            for pnum, person_result in shot_result.items():
                merged[shot_id][pnum].update(person_result)

    with (output_dir / "dwpose_result.pkl").open("wb") as f:
        pickle.dump(merged, f)
    print(f"[dwpose] wrote {output_dir / 'dwpose_result.pkl'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", "--data_dir", dest="data_dir", type=Path, required=True)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--body-threshold", "--body_threshold", dest="body_threshold", type=float, default=0.3)
    parser.add_argument("--conf-threshold", "--conf_threshold", dest="conf_threshold", type=float, default=0.5)
    parser.add_argument("--boundary-weight", "--boundary_weight", dest="boundary_weight", type=float, default=1.0)
    parser.add_argument("--boundary-length", "--boundary_length", dest="boundary_length", type=float, default=0.1)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
