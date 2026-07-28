"""Camera trajectory generation for GEN3C."""

from __future__ import annotations

import torch

from studiorecon.utils.geometry import quat_to_rotmat, rotmat_to_quat, slerp


def interpolate_cameras(
    w2cs: torch.Tensor,
    intrinsics: torch.Tensor,
    num_per_pair: int = 119,
    loop: bool = True,
    circular_path: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate interpolated camera trajectory in the same order used by the original pipeline."""
    c2ws = torch.linalg.inv(w2cs)
    translations = c2ws[:, :3, 3]

    centered = translations - translations.mean(0, keepdim=True)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    plane = vh[:2].T
    trans_2d = centered @ plane
    angles = torch.atan2(trans_2d[:, 1], trans_2d[:, 0])
    sorted_indices = torch.argsort(angles)

    camera_pairs = []
    for pair_idx in range(len(w2cs)):
        if pair_idx == len(w2cs) - 1 and not loop:
            break
        camera_pairs.append((sorted_indices[pair_idx].item(), sorted_indices[(pair_idx + 1) % len(w2cs)].item()))

    scene_center = translations.mean(dim=0) if circular_path else None
    total_c2ws = []
    total_intrinsics = []

    for pair_idx, (cam_id_1, cam_id_2) in enumerate(camera_pairs):
        c2w_1, c2w_2 = c2ws[cam_id_1], c2ws[cam_id_2]
        k_1, k_2 = intrinsics[cam_id_1], intrinsics[cam_id_2]
        r_1, t_1 = c2w_1[:3, :3], c2w_1[:3, 3]
        r_2, t_2 = c2w_2[:3, :3], c2w_2[:3, 3]
        q_1 = rotmat_to_quat(r_1)
        q_2 = rotmat_to_quat(r_2)

        total_c2ws.append(c2w_1)
        total_intrinsics.append(k_1)

        for alpha in (step / (num_per_pair + 1) for step in range(1, num_per_pair + 1)):
            rotation = quat_to_rotmat(slerp(q_1, q_2, alpha))
            if circular_path:
                assert scene_center is not None
                v_1 = t_1 - scene_center
                v_2 = t_2 - scene_center
                v_1_norm = v_1 / (torch.norm(v_1) + 1e-8)
                v_2_norm = v_2 / (torch.norm(v_2) + 1e-8)
                theta = torch.acos(torch.clamp(torch.dot(v_1_norm, v_2_norm), -1.0, 1.0))
                if theta < 1e-6:
                    translation = (1 - alpha) * t_1 + alpha * t_2
                else:
                    sin_theta = torch.sin(theta)
                    w_1 = torch.sin((1 - alpha) * theta) / sin_theta
                    w_2 = torch.sin(alpha * theta) / sin_theta
                    translation = scene_center + w_1 * v_1 + w_2 * v_2
            else:
                translation = (1 - alpha) * t_1 + alpha * t_2

            c2w = torch.eye(4, dtype=c2w_1.dtype, device=c2w_1.device)
            c2w[:3, :3] = rotation
            c2w[:3, 3] = translation
            total_c2ws.append(c2w)
            total_intrinsics.append((1 - alpha) * k_1 + alpha * k_2)

        if pair_idx == len(camera_pairs) - 1:
            total_c2ws.append(c2w_2)
            total_intrinsics.append(k_2)

    return torch.linalg.inv(torch.stack(total_c2ws, dim=0)), torch.stack(total_intrinsics, dim=0), sorted_indices
