"""Merge CoMotion 3D SMPL tracks with DWPose 2D detections."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import torch

from studiorecon.preprocessing.pose.utils import dwpose_to_op25, smpl_to_op25


def _mean_valid_joint_distance(a: torch.Tensor, b: torch.Tensor) -> float | None:
    total = 0.0
    count = 0
    for ja, jb in zip(a, b):
        if not ja.isnan().all() and not jb.isnan().all():
            total += torch.sqrt(((ja[:2] - jb[:2]) ** 2).sum()).item()
            count += 1
    return None if count == 0 else total / count


def _select_dwpose_candidate(comotion_j2d: torch.Tensor, dwpose_candidates: torch.Tensor) -> torch.Tensor | None:
    if dwpose_candidates.shape[0] == 0:
        return None
    if dwpose_candidates.shape[0] == 1:
        return dwpose_candidates[0]

    co_op25 = torch.stack(smpl_to_op25(comotion_j2d), dim=0)
    best_idx = -1
    best_distance = float("inf")
    for idx, candidate in enumerate(dwpose_candidates):
        cand_op25 = torch.stack(dwpose_to_op25(candidate), dim=0)
        distance = _mean_valid_joint_distance(co_op25, cand_op25)
        if distance is not None and distance < best_distance:
            best_distance = distance
            best_idx = idx
    return None if best_idx < 0 else dwpose_candidates[best_idx]


def merge_2d3d(data_dir: Path) -> Path:
    comotion_path = data_dir / "comotion" / "comotion_result.pkl"
    dwpose_path = data_dir / "dwpose" / "dwpose_result.pkl"
    if not comotion_path.exists():
        raise FileNotFoundError(comotion_path)
    if not dwpose_path.exists():
        raise FileNotFoundError(dwpose_path)

    with comotion_path.open("rb") as f:
        comotion_result = pickle.load(f)
    with dwpose_path.open("rb") as f:
        dwpose_result = pickle.load(f)

    for shot_id, shot_co_result in comotion_result.items():
        if shot_id not in dwpose_result:
            continue
        shot_dw_result = dwpose_result[shot_id]
        for pnum, person_co_result in shot_co_result.items():
            if pnum not in shot_dw_result:
                continue
            person_dw_result = shot_dw_result[pnum]
            for fname, frame_co_result in person_co_result.items():
                if fname not in person_dw_result:
                    continue
                frame_dw = person_dw_result[fname]
                dw_j2d = _select_dwpose_candidate(frame_co_result["j2d"], frame_dw["body"])
                if dw_j2d is None:
                    continue

                frame_co_result["j2d"] = torch.stack(smpl_to_op25(frame_co_result["j2d"]), dim=0)
                frame_co_result["body"] = torch.stack(dwpose_to_op25(dw_j2d), dim=0)
                frame_co_result["left_hand"] = frame_dw["left_hand"]
                frame_co_result["right_hand"] = frame_dw["right_hand"]
                frame_co_result["face"] = frame_dw["face"]

    output_path = data_dir / "merged_result.pkl"
    with output_path.open("wb") as f:
        pickle.dump(comotion_result, f)
    print(f"[merge_2d3d] wrote {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", "--data_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    merge_2d3d(args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
