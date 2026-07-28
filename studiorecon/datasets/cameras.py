"""Camera calibration parsing and undistortion maps for raw dataset ingestion.

Two calibration sources are supported:

* COLMAP `cameras.txt` / `images.txt` with the `OPENCV_FISHEYE` model, used by
  EgoHumans and Harmony4D.
* EasyMocap-style `intri.yml` with the standard OpenCV pinhole distortion model,
  used by Mobile Stage and SelfCap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    """Intrinsics and distortion for one physical camera."""

    K: np.ndarray
    D: np.ndarray
    width: int
    height: int
    fisheye: bool
    #: Identifier recorded in the eval-view mapping for traceability.
    camera_id: int | None = None


# --------------------------------------------------------------------------
# COLMAP (fisheye)
# --------------------------------------------------------------------------


def parse_colmap_cameras(cameras_txt: Path) -> dict[int, CameraCalibration]:
    """Parse a COLMAP `cameras.txt` into calibrations keyed by camera id."""
    cameras: dict[int, CameraCalibration] = {}
    for line in cameras_txt.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        camera_id = int(parts[0])
        width, height = int(parts[2]), int(parts[3])
        params = [float(value) for value in parts[4:]]
        if len(params) < 8:
            # Not a fisheye entry (e.g. an ego camera with a different model).
            continue
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        cameras[camera_id] = CameraCalibration(
            K=np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64),
            D=np.array(params[4:8], dtype=np.float64),
            width=width,
            height=height,
            fisheye=True,
            camera_id=camera_id,
        )
    return cameras


def parse_colmap_camera_ids(images_txt: Path) -> dict[str, int]:
    """Map camera directory name (e.g. `cam01`) to COLMAP camera id.

    COLMAP `images.txt` alternates a metadata line and a points line, so the
    points lines are skipped explicitly.
    """
    cam_to_id: dict[str, int] = {}
    skip_next = False
    for line in images_txt.read_text(encoding="utf-8").splitlines():
        if skip_next:
            skip_next = False
            continue
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        try:
            int(parts[0])
            camera_id = int(parts[8])
        except ValueError:
            continue
        name = parts[9]
        skip_next = True
        if "/" in name:
            folder = name.split("/")[0]
            if folder.startswith("cam") and folder not in cam_to_id:
                cam_to_id[folder] = camera_id
    return cam_to_id


# --------------------------------------------------------------------------
# EasyMocap-style intri.yml (pinhole)
# --------------------------------------------------------------------------


def parse_intri_yml(intri_path: Path) -> dict[str, CameraCalibration]:
    """Parse an EasyMocap-style `intri.yml` into calibrations keyed by name.

    OpenCV writes these files in a YAML dialect that PyYAML rejects, so the
    matrices are extracted with regular expressions, matching the behavior of
    the original research scripts.
    """
    content = intri_path.read_text(encoding="utf-8")

    names_match = re.search(r'names:\s*\n((?:\s*-\s*"?\w+"?\s*\n)+)', content)
    if names_match:
        cam_names = re.findall(r'-\s*"?(\w+)"?', names_match.group(1))
    else:
        cam_names = re.findall(r"K_(\w+):", content)

    cameras: dict[str, CameraCalibration] = {}
    for cam_name in cam_names:
        k_match = re.search(rf"K_{cam_name}:.*?data:\s*\[([\d\.\-\,\se\+]+)\]", content, re.DOTALL)
        if not k_match:
            continue
        K = np.array([float(v) for v in k_match.group(1).split(",")], dtype=np.float64).reshape(3, 3)

        d_match = re.search(rf"D_{cam_name}:.*?data:\s*\[([\d\.\-\,\se\+]+)\]", content, re.DOTALL)
        D = (
            np.array([float(v) for v in d_match.group(1).split(",")], dtype=np.float64)
            if d_match
            else np.zeros(5, dtype=np.float64)
        )

        w_match = re.search(rf"W_{cam_name}:\s*([\d\.]+)", content)
        h_match = re.search(rf"H_{cam_name}:\s*([\d\.]+)", content)
        cameras[cam_name] = CameraCalibration(
            K=K,
            D=D,
            width=int(float(w_match.group(1))) if w_match else 0,
            height=int(float(h_match.group(1))) if h_match else 0,
            fisheye=False,
        )
    return cameras


# --------------------------------------------------------------------------
# Undistortion maps
# --------------------------------------------------------------------------


def build_undistort_maps(
    calib: CameraCalibration,
    size: tuple[int, int],
    *,
    training_view: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `cv2.remap` maps reproducing the released dataset inputs.

    `size` is the source `(width, height)`.

    The fisheye datasets use a different target intrinsic matrix per view role:

    * training views keep the wider field of view produced by
      `estimateNewCameraMatrixForUndistortRectify(balance=0.0)`, about 0.91x the
      calibrated focal length, giving the reconstruction more scene context;
    * evaluation views keep the calibrated intrinsics, with the principal point
      centered.

    Verified byte-identical against the released scene inputs.
    """
    import cv2

    width, height = size
    if calib.fisheye:
        if training_view:
            new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                calib.K, calib.D, (width, height), np.eye(3), balance=0.0
            )
            map_type = cv2.CV_32FC1
        else:
            # For the released datasets the calibrated principal point is already
            # at the image center, so centering only matters for cameras where
            # it is not.
            new_K = calib.K.copy()
            new_K[0, 2], new_K[1, 2] = width / 2, height / 2
            map_type = cv2.CV_16SC2
        return cv2.fisheye.initUndistortRectifyMap(
            calib.K, calib.D, np.eye(3), new_K, (width, height), map_type
        )

    # Pinhole datasets crop to the valid region so undistortion leaves no black
    # margins, using the same target matrix for training and evaluation views.
    new_K, _roi = cv2.getOptimalNewCameraMatrix(
        calib.K, calib.D, (width, height), alpha=0, newImgSize=(width, height)
    )
    return cv2.initUndistortRectifyMap(
        calib.K, calib.D, None, new_K, (width, height), cv2.CV_32FC1
    )
