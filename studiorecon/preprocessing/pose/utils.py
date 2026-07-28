"""Pose format conversion utilities."""

from __future__ import annotations

import numpy as np
import torch


def smpl_to_op25(smpl_joints):
    """Convert SMPL-24 projected joints to OpenPose-25 layout."""
    op25 = [torch.tensor([np.nan, np.nan], dtype=torch.float32) for _ in range(25)]
    mapping = [
        (15, 0),
        (12, 1),
        (17, 2),
        (19, 3),
        (21, 4),
        (16, 5),
        (18, 6),
        (20, 7),
        (0, 8),
        (2, 9),
        (5, 10),
        (8, 11),
        (1, 12),
        (4, 13),
        (7, 14),
        (10, 19),
        (10, 21),
        (11, 22),
        (11, 24),
    ]
    for smpl_idx, op_idx in mapping:
        if smpl_idx < len(smpl_joints):
            op25[op_idx] = smpl_joints[smpl_idx]
    return op25


def dwpose_to_op25(dw_joints):
    """Convert DWPose body+foot joints to OpenPose-25 layout."""
    joint_indices = np.array(
        [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
        dtype=np.int32,
    )
    op25 = [torch.tensor([np.nan, np.nan, np.nan], dtype=torch.float32) for _ in range(25)]
    for src_idx, op_idx in enumerate(joint_indices):
        op25[op_idx] = dw_joints[src_idx]

    left_hip = dw_joints[11]
    right_hip = dw_joints[8]
    if not left_hip.isnan().all() and not right_hip.isnan().all():
        op25[8] = (left_hip + right_hip) / 2.0
    return op25
