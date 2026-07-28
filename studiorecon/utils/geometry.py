"""Small geometry helpers used across StudioRecon."""

from __future__ import annotations

import torch


def rotmat_to_quat(rotation_matrix: torch.Tensor) -> torch.Tensor:
    """Convert a 3x3 rotation matrix to a quaternion in ``w, x, y, z`` order."""
    tr = rotation_matrix.trace()
    if tr > 0:
        scale = torch.sqrt(tr + 1.0) * 2
        qw = 0.25 * scale
        qx = (rotation_matrix[2, 1] - rotation_matrix[1, 2]) / scale
        qy = (rotation_matrix[0, 2] - rotation_matrix[2, 0]) / scale
        qz = (rotation_matrix[1, 0] - rotation_matrix[0, 1]) / scale
    elif (rotation_matrix[0, 0] > rotation_matrix[1, 1]) and (rotation_matrix[0, 0] > rotation_matrix[2, 2]):
        scale = torch.sqrt(1.0 + rotation_matrix[0, 0] - rotation_matrix[1, 1] - rotation_matrix[2, 2]) * 2
        qw = (rotation_matrix[2, 1] - rotation_matrix[1, 2]) / scale
        qx = 0.25 * scale
        qy = (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / scale
        qz = (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / scale
    elif rotation_matrix[1, 1] > rotation_matrix[2, 2]:
        scale = torch.sqrt(1.0 + rotation_matrix[1, 1] - rotation_matrix[0, 0] - rotation_matrix[2, 2]) * 2
        qw = (rotation_matrix[0, 2] - rotation_matrix[2, 0]) / scale
        qx = (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / scale
        qy = 0.25 * scale
        qz = (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / scale
    else:
        scale = torch.sqrt(1.0 + rotation_matrix[2, 2] - rotation_matrix[0, 0] - rotation_matrix[1, 1]) * 2
        qw = (rotation_matrix[1, 0] - rotation_matrix[0, 1]) / scale
        qx = (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / scale
        qy = (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / scale
        qz = 0.25 * scale

    quaternion = torch.stack([qw, qx, qy, qz]).to(rotation_matrix.device)
    return quaternion / (quaternion.norm() + 1e-8)


def quat_to_rotmat(quaternion: torch.Tensor) -> torch.Tensor:
    """Convert a quaternion in ``w, x, y, z`` order to a 3x3 rotation matrix."""
    q = quaternion / (quaternion.norm() + 1e-8)
    w, x, y, z = q

    matrix = torch.zeros((3, 3), dtype=quaternion.dtype, device=quaternion.device)
    matrix[0, 0] = 1 - 2 * (y * y + z * z)
    matrix[0, 1] = 2 * (x * y - w * z)
    matrix[0, 2] = 2 * (x * z + w * y)
    matrix[1, 0] = 2 * (x * y + w * z)
    matrix[1, 1] = 1 - 2 * (x * x + z * z)
    matrix[1, 2] = 2 * (y * z - w * x)
    matrix[2, 0] = 2 * (x * z - w * y)
    matrix[2, 1] = 2 * (y * z + w * x)
    matrix[2, 2] = 1 - 2 * (x * x + y * y)
    return matrix


def slerp(q1: torch.Tensor, q2: torch.Tensor, alpha: float) -> torch.Tensor:
    """Spherical linear interpolation between two quaternions."""
    q1 = q1 / (q1.norm() + 1e-8)
    q2 = q2 / (q2.norm() + 1e-8)
    dot = torch.dot(q1, q2)
    if dot < 0.0:
        q2 = -q2
        dot = -dot
    dot = torch.clamp(dot, -1.0, 1.0)

    if dot > 0.9995:
        result = q1 + alpha * (q2 - q1)
        return result / (result.norm() + 1e-8)

    theta_0 = torch.acos(dot)
    theta = theta_0 * alpha
    sin_theta_0 = torch.sin(theta_0)
    sin_theta = torch.sin(theta)

    s0 = torch.cos(theta) - dot * sin_theta / (sin_theta_0 + 1e-8)
    s1 = sin_theta / (sin_theta_0 + 1e-8)
    out = (s0 * q1) + (s1 * q2)
    return out / (out.norm() + 1e-8)
