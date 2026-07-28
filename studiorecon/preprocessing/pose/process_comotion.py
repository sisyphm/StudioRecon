"""Convert CoMotion outputs into StudioRecon track dictionaries."""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import List

import cv2
import torch
from tqdm import tqdm

from studiorecon.utils.image_ops import bbox_overlap_exceeds


def _import_comotion(comotion_root: Path):
    sys.path.insert(0, str(comotion_root))
    from src.comotion_demo.utils import dataloading, helper, smpl_kinematics

    return dataloading, helper, smpl_kinematics


def ensure_comotion_smpl_model(comotion_root: Path, smpl_model: Path) -> None:
    target = comotion_root / "src" / "comotion_demo" / "data" / "smpl" / "SMPL_NEUTRAL.pkl"
    if target.exists():
        return
    if not smpl_model.exists():
        raise FileNotFoundError(
            "CoMotion requires the neutral SMPL model. Download SMPL v1.1.0 "
            f"from https://smpl.is.tue.mpg.de/ and place it at {smpl_model}."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.symlink_to(smpl_model.resolve())
    except OSError:
        try:
            os.link(smpl_model, target)
        except OSError as exc:
            raise RuntimeError(
                "Could not link the SMPL model into CoMotion's expected path. "
                f"Create it manually at {target}, pointing to {smpl_model}."
            ) from exc


def remove_occluded_people(candidates, threshold: float) -> List[bool]:
    valid = [True for _ in range(len(candidates))]
    for i, cand in enumerate(candidates):
        if cand is None:
            continue
        for j, other in enumerate(candidates):
            if i == j or other is None:
                continue
            if bbox_overlap_exceeds(cand["bbox"], other["bbox"], threshold):
                if cand["j3d"][:, 2].mean() > other["j3d"][:, 2].mean():
                    valid[i] = False
                else:
                    valid[j] = False
    return valid


def process_shot_result(
    result_path: Path,
    image_dict: dict,
    start_fnum: int,
    frame_num: int,
    pnum_offset: int,
    comotion_root: Path,
):
    dataloading, helper, smpl_kinematics = _import_comotion(comotion_root)
    smpl_decoder = smpl_kinematics.SMPLKinematics()

    hmr_result = torch.load(result_path / "frames.pt")
    tracked_pnums = hmr_result["id"].unique().tolist()

    bbox_rows = []
    with (result_path / "frames.txt").open("r", encoding="utf-8") as f:
        for line in f:
            bbox_rows.append([float(x) for x in line.strip().split(",")])
    bbox_tensor = torch.tensor(bbox_rows)

    track_result = {pnum_offset + pnum: {} for pnum in tracked_pnums}
    hmr_tensor = torch.concat(
        [
            hmr_result["frame_idx"].unsqueeze(-1),
            torch.ones((len(hmr_result["id"]), 1), dtype=torch.float32),
            hmr_result["trans"],
            hmr_result["pose"],
            hmr_result["betas"],
        ],
        1,
    )

    sorted_frame_names = sorted(image_dict.keys())
    start_fid = start_fnum - 1
    for fid in range(frame_num):
        cur_fname = sorted_frame_names[start_fid + fid]
        image = dataloading.convert_image_to_tensor(image_dict[cur_fname])
        intrinsic = dataloading.get_default_K(image)

        for pnum in tracked_pnums:
            selected = hmr_result["id"] == pnum
            valid_fids = hmr_result["frame_idx"][selected]
            if fid not in valid_fids.tolist():
                continue
            idx = valid_fids.tolist().index(fid)
            smpl_data = hmr_tensor[selected][:, 1:]
            bbox_data = bbox_tensor[selected][:, 2:6]
            pred_3d = smpl_decoder(smpl_data[idx][-10:], smpl_data[idx][4:-10], smpl_data[idx][1:4])
            pred_2d = helper.project_to_2d(intrinsic, pred_3d)
            track_result[pnum_offset + pnum][cur_fname] = {
                "bbox": bbox_data[idx],
                "smpl_param": smpl_data[idx],
                "H": image_dict[cur_fname].shape[0],
                "W": image_dict[cur_fname].shape[1],
                "j3d": pred_3d,
                "j2d": pred_2d,
            }

        candidates = [
            track_result[pnum_offset + pnum].get(cur_fname)
            for pnum in tracked_pnums
        ]
        for idx, is_valid in enumerate(remove_occluded_people(candidates, threshold=0.8)):
            if not is_valid:
                del track_result[pnum_offset + tracked_pnums[idx]][cur_fname]

    return track_result


def process_comotion(data_dir: Path, comotion_root: Path, smpl_model: Path) -> Path:
    ensure_comotion_smpl_model(comotion_root, smpl_model)
    comotion_path = data_dir / "comotion"
    if not comotion_path.exists():
        raise FileNotFoundError(comotion_path)

    image_dict = {}
    for image_path in tqdm(sorted((data_dir / "frames").glob("*.png")), desc="Loading CoMotion frames"):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read {image_path}")
        image_dict[image_path.stem] = image

    boundaries = [0]
    shot_log = data_dir / "shot_change.log"
    if shot_log.exists():
        with shot_log.open("r", encoding="utf-8") as f:
            boundaries.extend(int(line.strip()) for line in f if line.strip())
    boundaries.append(len(image_dict))

    detected_count = 0
    shot_results = {}
    for shot_id, shot_dir in enumerate(sorted(comotion_path.glob("shot_*"))):
        start_fnum = boundaries[shot_id] + 1
        frame_num = boundaries[shot_id + 1] - boundaries[shot_id]
        shot_result = process_shot_result(
            shot_dir,
            image_dict,
            start_fnum,
            frame_num,
            detected_count,
            comotion_root,
        )
        shot_results[shot_id] = shot_result
        detected_count += len(shot_result)

    output_path = data_dir / "comotion" / "comotion_result.pkl"
    with output_path.open("wb") as f:
        pickle.dump(shot_results, f)
    print(f"[process_comotion] wrote {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", "--data_dir", type=Path, required=True)
    parser.add_argument("--comotion-root", type=Path, required=True)
    parser.add_argument("--smpl-model", "--smpl_model", type=Path, required=True)
    args = parser.parse_args(argv)
    process_comotion(args.data_dir, args.comotion_root, args.smpl_model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
