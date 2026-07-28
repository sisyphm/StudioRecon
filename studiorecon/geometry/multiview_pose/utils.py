"""
Utility functions for multi-view geometry and camera operations.
"""
import numpy as np
from typing import Tuple, List


class CameraParameters:
    """Camera intrinsics and extrinsics."""

    def __init__(self, K: np.ndarray, R: np.ndarray, T: np.ndarray,
                 dist: np.ndarray = None, width: int = None, height: int = None):
        """
        Args:
            K: 3x3 intrinsic matrix
            R: 3x3 rotation matrix (world to camera)
            T: 3x1 translation vector (world to camera)
            dist: Distortion coefficients
            width: Image width
            height: Image height
        """
        self.K = K
        self.R = R
        self.T = T
        self.dist = dist if dist is not None else np.zeros(5)
        self.width = width
        self.height = height

        # Precompute projection matrix P = K @ [R|T]
        self.P = K @ np.hstack([R, T.reshape(3, 1)])

    def project(self, points_3d: np.ndarray) -> np.ndarray:
        """
        Project 3D points to 2D.

        Args:
            points_3d: (N, 3) array of 3D points

        Returns:
            (N, 2) array of 2D points
        """
        # Transform to camera coordinates
        points_cam = (self.R @ points_3d.T).T + self.T

        # Project to image plane
        points_2d = (self.K @ points_cam.T).T
        points_2d = points_2d[:, :2] / points_2d[:, 2:3]

        return points_2d

    def unproject_ray(self, point_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get ray origin and direction for a 2D point.

        Args:
            point_2d: (2,) or (N, 2) array of 2D points

        Returns:
            origin: (3,) camera center in world coordinates
            direction: (3,) or (N, 3) ray direction in world coordinates (normalized)
        """
        # Camera center in world coordinates
        origin = -self.R.T @ self.T

        # Convert to homogeneous coordinates
        if point_2d.ndim == 1:
            point_2d = point_2d.reshape(1, 2)

        points_hom = np.hstack([point_2d, np.ones((len(point_2d), 1))])

        # Unproject to camera coordinates
        points_cam = np.linalg.inv(self.K) @ points_hom.T

        # Transform to world coordinates and normalize
        directions = self.R.T @ points_cam
        directions = directions.T
        directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)

        if len(directions) == 1:
            return origin, directions[0]
        return origin, directions


def triangulate_dlt(points_2d: List[np.ndarray], cameras: List[CameraParameters],
                     confidence: List[np.ndarray] = None, debug: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Triangulate 3D point from multiple 2D observations using DLT.

    Args:
        points_2d: List of (N, 2) arrays, one per camera
        cameras: List of CameraParameters
        confidence: Optional list of (N,) confidence scores
        debug: Print debug information

    Returns:
        points_3d: (N, 3) array of triangulated points
        reprojection_errors: (N, M) array of reprojection errors per view
    """
    n_views = len(points_2d)
    n_points = len(points_2d[0])

    points_3d = np.zeros((n_points, 3))
    reprojection_errors = np.zeros((n_points, n_views))

    if debug:
        print(f"\n[DLT Debug] n_views={n_views}, n_points={n_points}")

    for i in range(n_points):
        # Build matrix A for DLT
        A = []
        valid_views = []

        for view_idx in range(n_views):
            conf_val = confidence[view_idx][i] if confidence is not None else 1.0
            if confidence is not None and conf_val < 0.15:
                if debug and i == 0:
                    print(f"  Keypoint {i}, view {view_idx}: conf={conf_val:.2f} (too low, skipped)")
                continue

            pt = points_2d[view_idx][i]
            P = cameras[view_idx].P

            A.append(pt[0] * P[2] - P[0])
            A.append(pt[1] * P[2] - P[1])
            valid_views.append(view_idx)

            if debug and i == 0:
                print(f"  Keypoint {i}, view {view_idx}: pt={pt}, conf={conf_val:.2f}")

        if len(valid_views) < 2:
            # Not enough views for triangulation
            points_3d[i] = np.nan
            reprojection_errors[i, :] = np.nan
            if debug and i == 0:
                print(f"  Keypoint {i}: only {len(valid_views)} valid views, setting to NaN")
            continue

        A = np.array(A)

        # Solve using SVD
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        X = X / X[3]  # Convert to inhomogeneous coordinates
        points_3d[i] = X[:3]

        if debug and i == 0:
            print(f"  Keypoint {i}: triangulated 3D = {X[:3]}")

        # Compute reprojection error for all views
        for view_idx in range(n_views):
            if confidence is not None and confidence[view_idx][i] < 0.15:
                reprojection_errors[i, view_idx] = np.inf
            else:
                proj = cameras[view_idx].project(points_3d[i:i+1])[0]
                error = np.linalg.norm(proj - points_2d[view_idx][i])
                reprojection_errors[i, view_idx] = error

                if debug and i == 0:
                    print(f"    View {view_idx}: reprojection error = {error:.2f}px")

    return points_3d, reprojection_errors


def compute_epipolar_distance(point_2d: np.ndarray,
                              cam1: CameraParameters,
                              cam2: CameraParameters) -> float:
    """
    Compute epipolar distance between a point in cam1 and cam2.

    Args:
        point_2d: (2,) point in cam1
        cam1: Camera parameters for view 1
        cam2: Camera parameters for view 2

    Returns:
        Distance to epipolar line in cam2
    """
    # Compute fundamental matrix F = K2^-T @ [t]_x @ R @ K1^-1
    # where R, t are relative rotation/translation from cam1 to cam2
    R_rel = cam2.R @ cam1.R.T
    t_rel = cam2.T - cam2.R @ cam1.R.T @ cam1.T

    # Skew-symmetric matrix
    t_x = np.array([
        [0, -t_rel[2], t_rel[1]],
        [t_rel[2], 0, -t_rel[0]],
        [-t_rel[1], t_rel[0], 0]
    ])

    F = np.linalg.inv(cam2.K).T @ t_x @ R_rel @ np.linalg.inv(cam1.K)

    # Compute epipolar line in cam2: l = F @ p1
    p1_hom = np.append(point_2d, 1)
    epipolar_line = F @ p1_hom

    return epipolar_line


def point_to_line_distance(point: np.ndarray, line: np.ndarray) -> float:
    """
    Compute distance from point to line in homogeneous coordinates.

    Args:
        point: (2,) point coordinates
        line: (3,) line coefficients [a, b, c] where ax + by + c = 0

    Returns:
        Distance from point to line
    """
    point_hom = np.append(point, 1)
    return abs(np.dot(line, point_hom)) / np.sqrt(line[0]**2 + line[1]**2)

