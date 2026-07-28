"""
NLF (Neural Lifting Field) wrapper for StudioRecon.

This module wraps the NLF model to provide 2D+3D keypoint inference
and SMPL fitting. The helper code is vendored from the upstream NLF wrapper so
the release pipeline does not depend on its source tree at runtime.

IMPORTANT: NLF is REQUIRED. No fallback to DWPose + triangulation.

Key benefits of NLF:
- Multi-view aware inference (implicit cross-view consistency)
- Direct 3D keypoint prediction (no separate triangulation)
- More robust to occlusion
- Includes uncertainty estimates
- Built-in SMPL fitter optimized for NLF output

Implementation Note:
    The NLFModelWrapper class below is adapted from the upstream NLF implementation.
    It requires the helper modules (ptu3d, ptu, warping) which are also
    included inline to avoid external dependencies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Literal, Tuple
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import math


@dataclass
class NLFConfig:
    """Configuration for NLF inference."""
    # Model path (relative to project root or absolute)
    model_path: str = "checkpoints/nlf_l_multi_0.3.2.torchscript"

    # Inference settings
    use_half_precision: bool = True  # FP16 for memory efficiency
    internal_batch_size: int = 64  # Max crops per batch
    antialias_factor: int = 1  # Image pyramid for antialiasing

    # Augmentation settings
    num_aug: int = 1  # Number of augmentations (1 = no augmentation)
    rot_aug_max_degrees: float = 25.0  # Max rotation augmentation
    default_fov_degrees: float = 55.0  # Default FOV if not specified

    # Skeleton format
    skeleton_name: str = "smpl_24"  # or "h36m_17", "coco_17"

    # SMPL fitting defaults used by the upstream NLF wrapper.
    smpl_beta_regularizer: float = 10.0
    smpl_beta_regularizer2: float = 0.0
    smpl_final_adjust_rots: bool = True
    smpl_num_iter: int = 30


# ============================================================================
# Helper functions vendored from upstream NLF ptu.py.
# ============================================================================

def weighted_geometric_median(
    x: torch.Tensor,
    w: Optional[torch.Tensor],
    n_iter: int = 10,
    dim: int = -2,
    eps: float = 1e-1,
    keepdim: bool = False,
):
    if dim < 0:
        dim = len(x.shape) + dim

    if w is None:
        w = torch.ones_like(x[..., :1])
    else:
        w = w.unsqueeze(-1)

    new_weights = w
    y = weighted_mean(x, new_weights, dim=dim, keepdim=True)
    for _ in range(n_iter):
        dist = torch.norm(x - y, dim=-1, keepdim=True)
        new_weights = w / (dist + eps)
        y = weighted_mean(x, new_weights, dim=dim, keepdim=True)

    if not keepdim:
        y = y.squeeze(dim)

    return y, new_weights.squeeze(-1)


def weighted_mean(
    x: torch.Tensor, w: torch.Tensor, dim: int = -2, keepdim: bool = False
):
    return (x * w).sum(dim=dim, keepdim=keepdim) / w.sum(dim=dim, keepdim=keepdim)


def linspace(
    start: float,
    stop: float,
    num: int,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
    endpoint: bool = True,
):
    start = torch.as_tensor(start, device=device, dtype=dtype)
    stop = torch.as_tensor(stop, device=device, dtype=dtype)

    if endpoint:
        if num == 1:
            return torch.mean(torch.stack([start, stop], dim=0), dim=0, keepdim=True)
        else:
            return torch.linspace(start, stop, num, device=device, dtype=dtype)
    else:
        if num > 1:
            step = (stop - start) / num
            return torch.linspace(start, stop - step, num, device=device, dtype=dtype)
        else:
            return torch.linspace(start, stop, num, device=device, dtype=dtype)


# ============================================================================
# Helper functions vendored from upstream NLF ptu3d.py.
# ============================================================================

def scale_align(poses):
    square_scales = torch.mean(torch.square(poses), dim=(-2, -1), keepdim=True)
    mean_square_scale = torch.mean(square_scales, dim=-3, keepdim=True)
    return poses * torch.sqrt(mean_square_scale / square_scales)


def to_homogeneous(x):
    return torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)


def project(points):
    return points[..., :2] / points[..., 2:3]


def intrinsic_matrix_from_field_of_view(
    fov_degrees: float, imshape: List[int], device: Optional[torch.device] = None
):
    imshape = torch.tensor(imshape, dtype=torch.float32, device=device)
    fov_radians = fov_degrees * torch.tensor(torch.pi / 180, dtype=torch.float32, device=device)
    larger_side = torch.max(imshape)
    focal_length = larger_side / (torch.tan(fov_radians / 2) * 2)
    _0 = torch.tensor(0, dtype=torch.float32, device=device)
    _1 = torch.tensor(1, dtype=torch.float32, device=device)

    return (
        torch.stack(
            [
                focal_length,
                _0,
                (imshape[1] - 1) / 2,
                _0,
                focal_length,
                (imshape[0] - 1) / 2,
                _0,
                _0,
                _1,
            ],
            dim=-1,
        )
        .unflatten(-1, (3, 3))
        .unsqueeze(0)
    )


def rotation_mat(angle: torch.Tensor, rot_axis: str):
    sin = torch.sin(angle)
    cos = torch.cos(angle)
    _0 = torch.zeros_like(angle)
    _1 = torch.ones_like(angle)

    if rot_axis == 'x':
        elems = [_1, _0, _0, _0, cos, sin, _0, -sin, cos]
    elif rot_axis == 'y':
        elems = [cos, _0, -sin, _0, _1, _0, sin, _0, cos]
    else:
        elems = [cos, -sin, _0, sin, cos, _0, _0, _0, _1]

    return torch.stack(elems, dim=-1).unflatten(-1, (3, 3))


# ============================================================================
# Helper functions vendored from upstream NLF warping.py.
# ============================================================================

def distort_points(undist_points2d: torch.Tensor, distortion_coeffs: torch.Tensor):
    if distortion_coeffs.shape[-1] == 4:
        return distort_points_fisheye(undist_points2d, distortion_coeffs)
    else:
        a, b, c = distortion_formula_parts(undist_points2d, distortion_coeffs)
        return undist_points2d * (a + b) + c


def distortion_formula_parts(
    undist_points2d: torch.Tensor, distortion_coeffs: torch.Tensor
):
    d = pad_axis_to_size(distortion_coeffs, 12, -1)
    broadcast_shape = (
        ([-1] if d.ndim > 1 else [])
        + [1] * (undist_points2d.ndim - d.ndim)
        + [12]
    )
    d = torch.reshape(d, broadcast_shape)

    r2 = torch.sum(torch.square(undist_points2d), dim=-1, keepdim=True)
    a = (((d[..., 4:5] * r2 + d[..., 1:2]) * r2 + d[..., 0:1]) * r2 + 1) / (
        ((d[..., 7:8] * r2 + d[..., 6:7]) * r2 + d[..., 5:6]) * r2 + 1
    )

    p2_1 = torch.flip(d[..., 2:4], dims=[-1])
    b = 2 * torch.sum(undist_points2d * p2_1, dim=-1, keepdim=True)
    c = (d[..., 9:12:2] * r2 + p2_1 + d[..., 8:11:2]) * r2

    return a, b, c


def pad_axis_to_size(x: torch.Tensor, size: int, dim: int):
    paddings = [[0, 0]] * x.ndim
    paddings[dim] = [0, size - x.shape[dim]]

    ps: List[int] = []
    for p_ in paddings[::-1]:
        ps.extend(p_)

    return F.pad(x, ps)


def distort_points_fisheye(
    undist_points2d: torch.Tensor, distortion_coeffs: torch.Tensor
) -> torch.Tensor:
    d = distortion_coeffs
    broadcast_shape = (
        ([-1] if d.ndim > 1 else [])
        + [1] * (undist_points2d.ndim - d.ndim)
        + [4]
    )
    d = torch.reshape(d, broadcast_shape)

    r = torch.linalg.vector_norm(undist_points2d, dim=-1, keepdim=True)
    theta = torch.atan(r)
    theta2 = theta * theta
    theta_d = theta * (
        1 + d[..., 0:1] * theta2
        + d[..., 1:2] * theta2 * theta2
        + d[..., 2:3] * theta2 * theta2 * theta2
        + d[..., 3:4] * theta2 * theta2 * theta2 * theta2
    )
    return undist_points2d * (theta_d / torch.clamp(r, min=1e-8))


# ============================================================================
# Main functions
# ============================================================================

def confidence_from_uncertainty(w: torch.Tensor):
    return torch.exp(-5 * w)


def im_to_linear(im: torch.Tensor):
    if im.dtype == torch.uint8:
        return im.to(dtype=torch.float16).mul_(1.0 / 255.0).pow_(2.2)
    elif im.dtype == torch.uint16:
        return (
            im.to(dtype=torch.float16)
            .mul_(1.0 / 65504.0)
            .nan_to_num_(posinf=1.0)
            .pow_(2.2)
        )
    elif im.dtype == torch.float16:
        return im**2.2
    else:
        return im.to(dtype=torch.float16).pow_(2.2)


# ============================================================================
# NLFModelWrapper adapted from upstream NLF model_wrapper.py.
# ============================================================================

class NLFModelWrapper(nn.Module):
    """
    Wrapper around NLF TorchScript model.

    This implementation is adapted from upstream NLF with minimal
    modifications to avoid external dependencies.

    IMPORTANT: NLF checkpoint is REQUIRED. No fallbacks.
    """

    def __init__(
        self,
        config: NLFConfig = None,
        device: str = 'cuda',
    ):
        """
        Initialize NLF wrapper.

        Args:
            config: NLF configuration
            device: Target device

        Raises:
            FileNotFoundError: If NLF checkpoint is not found
            RuntimeError: If model loading fails
        """
        super().__init__()
        self.config = config or NLFConfig()
        self.device = device

        # Load NLF model (REQUIRED - no fallback)
        self.model = None
        self.skeleton_names = []
        self._load_model()

    def _load_model(self):
        """Load the NLF TorchScript model. Raises error if not found."""
        model_path = Path(self.config.model_path)

        # Try absolute path first, then relative to project root
        if not model_path.exists():
            project_root = Path(__file__).parent.parent.parent.parent
            model_path = project_root / self.config.model_path

        if not model_path.exists():
            raise FileNotFoundError(
                f"NLF checkpoint required but not found: {self.config.model_path}\n"
                f"Download from: https://github.com/isarandi/nlf/releases/tag/v0.3.2\n"
                f"Place the checkpoint at: {model_path}"
            )

        print(f"[NLF] Loading model from {model_path}")
        try:
            self.model = torch.jit.load(str(model_path), map_location=self.device)
            self.model.eval()
            print(f"[NLF] Model loaded successfully")

            # Get available skeleton formats
            if hasattr(self.model, 'per_skeleton_indices'):
                self.skeleton_names = list(self.model.per_skeleton_indices.keys())
                print(f"[NLF] Available skeletons: {self.skeleton_names}")
            else:
                self.skeleton_names = []

        except Exception as e:
            raise RuntimeError(
                f"Failed to load NLF model from {model_path}: {e}\n"
                f"Ensure the checkpoint is valid and compatible."
            )

    def get_skeleton_weights(self, skeleton_name: str) -> Dict[str, torch.Tensor]:
        """Get skeleton-specific weights for inference."""
        if skeleton_name not in self.skeleton_names:
            raise ValueError(
                f"Unknown skeleton: {skeleton_name}, available: {self.skeleton_names}"
            )

        inds = self.model.per_skeleton_indices[skeleton_name]
        cano_points = self.model.crop_model.canonical_locs()[inds]
        return self.model.get_weights_for_canonical_points(cano_points)

    @torch.inference_mode()
    def infer_skeleton_keypoints(
        self,
        images: torch.Tensor,
        boxes: List[torch.Tensor],
        intrinsic_matrix: Optional[torch.Tensor] = None,
        extrinsic_matrix: Optional[torch.Tensor] = None,
        distortion_coeffs: Optional[torch.Tensor] = None,
        world_up_vector: Optional[torch.Tensor] = None,
        skeleton_name: Optional[str] = None,
        use_half_precision: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Infer 2D+3D skeleton keypoints using NLF."""
        skeleton_name = skeleton_name or self.config.skeleton_name
        if skeleton_name not in self.skeleton_names:
            raise ValueError(
                f"Unknown skeleton name {skeleton_name}, use one of {self.skeleton_names}"
            )
        weights = self.get_skeleton_weights(skeleton_name)

        num_joints = weights["w_tensor"].shape[0]
        num_vertices = 0

        with torch.amp.autocast(
            "cuda", dtype=torch.float16, enabled=use_half_precision
        ):
            return self.forward(
                images=images,
                boxes=boxes,
                weights=weights,
                num_vertices=num_vertices,
                num_joints=num_joints,
                intrinsic_matrix=intrinsic_matrix,
                extrinsic_matrix=extrinsic_matrix,
                distortion_coeffs=distortion_coeffs,
                world_up_vector=world_up_vector,
            )

    @torch.inference_mode()
    def infer_smpl_keypoints(
        self,
        images: torch.Tensor,
        boxes: List[torch.Tensor],
        intrinsic_matrix: Optional[torch.Tensor] = None,
        extrinsic_matrix: Optional[torch.Tensor] = None,
        distortion_coeffs: Optional[torch.Tensor] = None,
        world_up_vector: Optional[torch.Tensor] = None,
        model_name: Literal["smpl", "smplx"] = "smpl",
        use_half_precision: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Infer SMPL keypoints (24 joints + 1024 vertices) using NLF.
        """
        if model_name not in ["smpl", "smplx"]:
            raise ValueError(f"Invalid model: {model_name}, expected 'smpl' or 'smplx'")

        fitter = getattr(self.model.fitters, model_name)
        num_vertices = fitter.body_model.num_vertices
        num_joints = fitter.body_model.num_joints

        weights = self.model.weights[model_name]
        if weights["w_tensor"].ndim == 0:
            weights = self.model.get_weights_for_canonical_points(
                self.model.cano_all[model_name]
            )

        with torch.amp.autocast(
            "cuda", dtype=torch.float16, enabled=use_half_precision
        ):
            return self.forward(
                images=images,
                boxes=boxes,
                weights=weights,
                num_vertices=num_vertices,
                num_joints=num_joints,
                intrinsic_matrix=intrinsic_matrix,
                extrinsic_matrix=extrinsic_matrix,
                distortion_coeffs=distortion_coeffs,
                world_up_vector=world_up_vector,
            )

    @torch.inference_mode()
    def fit_smpl_model(
        self,
        poses3d: torch.Tensor,
        confidences: torch.Tensor,
        model_name: Literal["smpl", "smplx"] = "smpl",
        num_iter: Optional[int] = None,
        beta_regularizer: Optional[float] = None,
        beta_regularizer2: Optional[float] = None,
        final_adjust_rots: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Fit SMPL model to 3D keypoints using NLF's internal fitter.

        This is IDENTICAL to 's approach.
        """
        if model_name not in ["smpl", "smplx"]:
            raise ValueError(f"Invalid model: {model_name}")

        # Use config defaults if not specified
        num_iter = num_iter if num_iter is not None else self.config.smpl_num_iter
        beta_regularizer = beta_regularizer if beta_regularizer is not None else self.config.smpl_beta_regularizer
        beta_regularizer2 = beta_regularizer2 if beta_regularizer2 is not None else self.config.smpl_beta_regularizer2
        final_adjust_rots = final_adjust_rots if final_adjust_rots is not None else self.config.smpl_final_adjust_rots

        # Shape should be (batch, n_keypoints, 3)
        assert poses3d.ndim == 3 and poses3d.shape[-1] == 3

        fitter = getattr(self.model.fitters, model_name)
        num_vertices = fitter.body_model.num_vertices
        num_joints = fitter.body_model.num_joints

        mean_poses = torch.mean(poses3d, dim=-2, keepdim=True)
        poses3d = poses3d - mean_poses

        joints_flat, vertices_flat = torch.split(
            poses3d, [num_joints, num_vertices], dim=-2
        )
        joints_weights, vertices_weights = torch.split(
            confidences, [num_joints, num_vertices], dim=-1
        )

        fit = fitter.fit(
            vertices_flat,
            joints_flat,
            vertex_weights=vertices_weights,
            joint_weights=joints_weights,
            num_iter=num_iter,
            beta_regularizer=beta_regularizer,
            beta_regularizer2=beta_regularizer2,
            final_adjust_rots=final_adjust_rots,
            requested_keys=["pose_rotvecs", "shape_betas", "trans"],
        )

        pose = fit["pose_rotvecs"]
        betas = fit["shape_betas"]
        trans = fit["trans"] + mean_poses.squeeze(-2)
        return {
            "pose": pose,
            "betas": betas,
            "trans": trans,
        }

    def forward(
        self,
        images: torch.Tensor,
        boxes: List[torch.Tensor],
        weights: Dict[str, torch.Tensor],
        num_vertices: int,
        num_joints: int,
        intrinsic_matrix: Optional[torch.Tensor] = None,
        extrinsic_matrix: Optional[torch.Tensor] = None,
        distortion_coeffs: Optional[torch.Tensor] = None,
        world_up_vector: Optional[torch.Tensor] = None,
    ):
        """Core forward pass adapted from upstream NLF."""
        cfg = self.config

        if images.ndim == 3:
            images = images.unsqueeze(0)

        if images.dtype == torch.uint8:
            images = images / 255.0

        images = im_to_linear(images)
        n_images = len(images)
        device = images.device

        if sum(len(b) for b in boxes) == 0:
            return self._predict_empty(images, num_vertices, num_joints)

        if intrinsic_matrix is None:
            intrinsic_matrix = intrinsic_matrix_from_field_of_view(
                cfg.default_fov_degrees, list(images.shape[2:4]), device=device
            )

        if len(intrinsic_matrix) == 1:
            intrinsic_matrix = torch.repeat_interleave(
                intrinsic_matrix, n_images, dim=0
            )

        if distortion_coeffs is None:
            distortion_coeffs = torch.zeros((n_images, 5), device=device)
        if len(distortion_coeffs) == 1:
            distortion_coeffs = torch.repeat_interleave(
                distortion_coeffs, n_images, dim=0
            )

        if extrinsic_matrix is None:
            extrinsic_matrix = torch.eye(4, device=device).unsqueeze(0)
        if len(extrinsic_matrix) == 1:
            extrinsic_matrix = torch.repeat_interleave(
                extrinsic_matrix, n_images, dim=0
            )

        # Repeat camera params for each box
        n_box_per_image = torch.tensor([len(b) for b in boxes], device=device)

        intrinsic_matrix = torch.repeat_interleave(
            intrinsic_matrix, n_box_per_image, dim=0
        )
        distortion_coeffs = torch.repeat_interleave(
            distortion_coeffs, n_box_per_image, dim=0
        )

        # Up-vector in camera-space
        if world_up_vector is None:
            world_up_vector = torch.tensor(
                [0, -1, 0], device=device, dtype=torch.float32
            )

        camspace_up = torch.einsum(
            "c,bCc->bC", world_up_vector, extrinsic_matrix[..., :3, :3]
        )
        camspace_up = torch.repeat_interleave(camspace_up, n_box_per_image, dim=0)

        # Set up test-time augmentation parameters
        num_aug = cfg.num_aug
        aug_gammas = linspace(0.6, 1.0, num_aug, dtype=torch.float32, device=device)

        aug_angle_range = cfg.rot_aug_max_degrees * (torch.pi / 180.0)
        aug_angles = linspace(
            -aug_angle_range,
            aug_angle_range,
            num_aug,
            dtype=torch.float32,
            device=device,
        )

        if num_aug == 1:
            aug_scales = torch.tensor([1.0], device=device, dtype=torch.float32)
        else:
            aug_scales = torch.cat(
                [
                    linspace(
                        0.8, 1.0, num_aug // 2,
                        endpoint=False, dtype=torch.float32, device=device,
                    ),
                    torch.linspace(
                        1.0, 1.1, num_aug - num_aug // 2,
                        dtype=torch.float32, device=device,
                    ),
                ],
                dim=0,
            )
        aug_should_flip = (
            torch.arange(0, num_aug, device=device) - num_aug // 2
        ) % 2 != 0
        aug_flipmat = torch.tensor(
            [[-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float32, device=device
        )
        aug_maybe_flipmat = torch.where(
            aug_should_flip[:, None, None],
            aug_flipmat,
            torch.eye(3, device=device),
        )
        aug_rotmat = rotation_mat(-aug_angles, rot_axis="z")
        aug_rotflipmat = aug_maybe_flipmat @ aug_rotmat

        poses3d_flat, uncert_flat = self._predict_in_batches(
            images,
            weights,
            intrinsic_matrix,
            distortion_coeffs,
            camspace_up,
            boxes,
            cfg.internal_batch_size,
            aug_should_flip,
            aug_rotflipmat,
            aug_gammas,
            aug_scales,
            cfg.antialias_factor,
        )

        poses3d_flat = scale_align(poses3d_flat)
        mean = torch.mean(poses3d_flat, dim=(-3, -2), keepdim=True)
        poses3d_flat_submean = (poses3d_flat - mean).float()
        poses3d_flat_submean, final_weights = weighted_geometric_median(
            poses3d_flat_submean, uncert_flat**-1.5, dim=-3, n_iter=10, eps=50.0
        )
        poses3d_flat = poses3d_flat_submean.double() + mean.squeeze(1)

        uncert_flat = weighted_mean(uncert_flat, final_weights, dim=-2)

        # Project 3D poses to get 2D poses
        poses2d_flat_normalized = to_homogeneous(
            distort_points(
                project(poses3d_flat.float()), distortion_coeffs
            )
        )
        poses2d_flat = torch.einsum(
            "bnk,bjk->bnj", poses2d_flat_normalized, intrinsic_matrix[:, :2, :]
        )

        n_box_per_image_list = [len(b) for b in boxes]

        if sum(n_box_per_image_list) == 0:
            return self._predict_empty(images, num_vertices, num_joints)

        n_box_per_image = torch.tensor(n_box_per_image_list, device=device)
        # Convert to world coordinates
        inv_extrinsic_matrix = torch.repeat_interleave(
            torch.linalg.inv(extrinsic_matrix.double()), n_box_per_image, dim=0
        )
        poses3d_flat = torch.einsum(
            "bnk,bjk->bnj",
            to_homogeneous(poses3d_flat),
            inv_extrinsic_matrix[:, :3, :],
        )

        vertices3d_flat, joints3d_flat = torch.split(
            poses3d_flat, [num_vertices, num_joints], dim=-2,
        )
        vertices2d_flat, joints2d_flat = torch.split(
            poses2d_flat, [num_vertices, num_joints], dim=-2,
        )
        vertices_uncertainties_flat, joints_uncertainties_flat = torch.split(
            uncert_flat, [num_vertices, num_joints], dim=-1,
        )

        vertices3d = list(torch.split(vertices3d_flat.float(), n_box_per_image_list))
        vertices2d = list(torch.split(vertices2d_flat.float(), n_box_per_image_list))
        joints3d = list(torch.split(joints3d_flat.float(), n_box_per_image_list))
        joints2d = list(torch.split(joints2d_flat.float(), n_box_per_image_list))
        vertices_uncertainties = list(
            torch.split(vertices_uncertainties_flat.float(), n_box_per_image_list)
        )
        joints_uncertainties = list(
            torch.split(joints_uncertainties_flat.float(), n_box_per_image_list)
        )

        batch_size = len(vertices3d)

        vertices_confidences = [
            torch.zeros_like(vertices2d[i][..., 0:1]) for i in range(batch_size)
        ]
        joints_confidences = [
            torch.zeros_like(joints2d[i][..., 0:1]) for i in range(batch_size)
        ]

        for i in range(batch_size):
            valid_vertices_mask = (
                torch.isfinite(vertices_uncertainties[i])
                & torch.isfinite(vertices3d[i]).all(dim=-1)
                & torch.isfinite(vertices2d[i]).all(dim=-1)
            )
            valid_joints_mask = (
                torch.isfinite(joints_uncertainties[i])
                & torch.isfinite(joints3d[i]).all(dim=-1)
                & torch.isfinite(joints2d[i]).all(dim=-1)
            )

            vertices3d[i] = torch.where(
                valid_vertices_mask.unsqueeze(-1),
                vertices3d[i],
                torch.zeros_like(vertices3d[i]),
            )
            joints3d[i] = torch.where(
                valid_joints_mask.unsqueeze(-1),
                joints3d[i],
                torch.zeros_like(joints3d[i]),
            )
            vertices2d[i] = torch.where(
                valid_vertices_mask.unsqueeze(-1),
                vertices2d[i],
                torch.zeros_like(vertices2d[i]),
            )
            joints2d[i] = torch.where(
                valid_joints_mask.unsqueeze(-1),
                joints2d[i],
                torch.zeros_like(joints2d[i]),
            )
            vertices_uncertainties[i] = torch.where(
                valid_vertices_mask,
                vertices_uncertainties[i],
                torch.zeros_like(vertices_uncertainties[i]),
            )
            joints_uncertainties[i] = torch.where(
                valid_joints_mask,
                joints_uncertainties[i],
                torch.zeros_like(joints_uncertainties[i]),
            )
            vertices_confidences[i] = torch.where(
                valid_vertices_mask,
                confidence_from_uncertainty(vertices_uncertainties[i]),
                torch.zeros_like(vertices_uncertainties[i]),
            )
            joints_confidences[i] = torch.where(
                valid_joints_mask,
                confidence_from_uncertainty(joints_uncertainties[i]),
                torch.zeros_like(joints_uncertainties[i]),
            )

        return dict(
            vertices3d=vertices3d,
            joints3d=joints3d,
            vertices2d=vertices2d,
            joints2d=joints2d,
            vertices_uncertainties=vertices_uncertainties,
            joints_uncertainties=joints_uncertainties,
            vertices_confidences=vertices_confidences,
            joints_confidences=joints_confidences,
        )

    def _predict_empty(
        self,
        image: torch.Tensor,
        num_vertices: int,
        num_joints: int,
    ):
        device = image.device

        vertices3d = torch.zeros(
            (0, num_vertices, 3), dtype=torch.float32, device=device
        )
        vertices2d = torch.zeros(
            (0, num_vertices, 2), dtype=torch.float32, device=device
        )
        joints3d = torch.zeros((0, num_joints, 3), dtype=torch.float32, device=device)
        joints2d = torch.zeros((0, num_joints, 2), dtype=torch.float32, device=device)
        vertices_uncertainties = torch.zeros(
            (0, num_vertices), dtype=torch.float32, device=device
        )
        vertices_confidences = torch.zeros(
            (0, num_vertices), dtype=torch.float32, device=device
        )
        joints_uncertainties = torch.zeros(
            (0, num_joints), dtype=torch.float32, device=device
        )
        joints_confidences = torch.zeros(
            (0, num_joints), dtype=torch.float32, device=device
        )

        n_images = image.shape[0]

        return dict(
            vertices3d=[vertices3d] * n_images,
            joints3d=[joints3d] * n_images,
            vertices2d=[vertices2d] * n_images,
            joints2d=[joints2d] * n_images,
            vertices_uncertainties=[vertices_uncertainties] * n_images,
            joints_uncertainties=[joints_uncertainties] * n_images,
            vertices_confidences=[vertices_confidences] * n_images,
            joints_confidences=[joints_confidences] * n_images,
        )

    def _predict_in_batches(
        self,
        images: torch.Tensor,
        weights: Dict[str, torch.Tensor],
        intrinsic_matrix: torch.Tensor,
        distortion_coeffs: torch.Tensor,
        camspace_up: torch.Tensor,
        boxes: List[torch.Tensor],
        internal_batch_size: int,
        aug_should_flip: torch.Tensor,
        aug_rotflipmat: torch.Tensor,
        aug_gammas: torch.Tensor,
        aug_scales: torch.Tensor,
        antialias_factor: int,
    ):
        num_aug = len(aug_gammas)
        boxes_per_batch = internal_batch_size // num_aug
        boxes_flat = torch.cat(boxes, dim=0)
        image_id_per_box = torch.repeat_interleave(
            torch.arange(len(boxes)), torch.tensor([len(b) for b in boxes])
        )

        if boxes_per_batch == 0:
            return self._predict_single_batch(
                images, weights, intrinsic_matrix, distortion_coeffs, camspace_up,
                boxes_flat, image_id_per_box, aug_rotflipmat, aug_should_flip,
                aug_scales, aug_gammas, antialias_factor,
            )
        else:
            n_total_boxes = len(boxes_flat)
            n_batches = int(math.ceil(n_total_boxes / boxes_per_batch))
            poses3d_batches = []
            uncert_batches = []
            for i in range(n_batches):
                batch_slice = slice(i * boxes_per_batch, (i + 1) * boxes_per_batch)
                poses3d, uncert = self._predict_single_batch(
                    images, weights,
                    intrinsic_matrix[batch_slice],
                    distortion_coeffs[batch_slice],
                    camspace_up[batch_slice],
                    boxes_flat[batch_slice],
                    image_id_per_box[batch_slice],
                    aug_rotflipmat, aug_should_flip, aug_scales, aug_gammas,
                    antialias_factor,
                )
                poses3d_batches.append(poses3d)
                uncert_batches.append(uncert)
            return torch.cat(poses3d_batches, dim=0), torch.cat(uncert_batches, dim=0)

    def _predict_single_batch(
        self,
        images: torch.Tensor,
        weights: Dict[str, torch.Tensor],
        intrinsic_matrix: torch.Tensor,
        distortion_coeffs: torch.Tensor,
        camspace_up: torch.Tensor,
        boxes: torch.Tensor,
        image_ids: torch.Tensor,
        aug_rotflipmat: torch.Tensor,
        aug_should_flip: torch.Tensor,
        aug_scales: torch.Tensor,
        aug_gammas: torch.Tensor,
        antialias_factor: int,
    ):
        # Get crops using model's internal crop function
        crops, new_intrinsic_matrix, R = self._get_crops(
            images, intrinsic_matrix, distortion_coeffs, camspace_up,
            boxes, image_ids, aug_rotflipmat, aug_scales, aug_gammas, antialias_factor,
        )

        # Flatten and predict
        new_intrinsic_matrix_flat = torch.reshape(new_intrinsic_matrix, (-1, 3, 3))
        res = self.model.crop_model.input_resolution
        crops_flat = torch.reshape(crops, (-1, 3, res, res))

        n_cases = crops.shape[1]
        aug_should_flip_flat = torch.repeat_interleave(aug_should_flip, n_cases, dim=0)

        poses_flat, uncert_flat = self.predict_multi_same_weights(
            crops_flat, new_intrinsic_matrix_flat, weights, aug_should_flip_flat
        )
        poses_flat = poses_flat.double()
        n_joints = poses_flat.shape[-2]

        poses = torch.reshape(poses_flat, [-1, n_cases, n_joints, 3])
        uncert = torch.reshape(uncert_flat, [-1, n_cases, n_joints])
        poses_orig_camspace = poses @ R.double()

        return poses_orig_camspace.transpose(0, 1), uncert.transpose(0, 1)

    def predict_multi_same_weights(
        self,
        image: torch.Tensor,
        intrinsic_matrix: torch.Tensor,
        weights: Dict[str, torch.Tensor],
        flip_canonicals_per_image: torch.Tensor,
    ):
        features_processed = self.model.crop_model.get_features(image)
        coords2d, coords3d, uncertainties = (
            self.model.crop_model.heatmap_head.decode_features_multi_same_weights(
                features_processed, weights, flip_canonicals_per_image
            )
        )

        with torch.amp.autocast("cuda", enabled=False):
            return self.model.crop_model.heatmap_head.reconstruct_absolute(
                coords2d.float(),
                coords3d.float(),
                uncertainties.float(),
                intrinsic_matrix.float(),
            )

    def _get_crops(
        self,
        images: torch.Tensor,
        intrinsic_matrix: torch.Tensor,
        distortion_coeffs: torch.Tensor,
        camspace_up: torch.Tensor,
        boxes: torch.Tensor,
        image_ids: torch.Tensor,
        aug_rotflipmat: torch.Tensor,
        aug_scales: torch.Tensor,
        aug_gammas: torch.Tensor,
        antialias_factor: int,
    ):
        with torch.amp.autocast("cuda", enabled=False):
            return self.model._get_crops(
                images,
                intrinsic_matrix.float(),
                distortion_coeffs.float(),
                camspace_up.float(),
                boxes.float(),
                image_ids,
                aug_rotflipmat.float(),
                aug_scales.float(),
                aug_gammas.float(),
                antialias_factor,
            )
