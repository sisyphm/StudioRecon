"""PyCOLMAP export utilities for dense initialization points."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np


def _require_pycolmap():
    try:
        import pycolmap
    except ImportError as exc:
        raise ImportError("Pi3 COLMAP export requires pycolmap. Install StudioRecon preprocessing dependencies.") from exc
    return pycolmap


def res_to_pycolmap(
    points3d: np.ndarray,
    points_xyf: np.ndarray,
    points_rgb: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    image_size: tuple[int, int],
    shared_camera: bool = False,
    camera_type: str = "PINHOLE",
):
    """Convert batched arrays to a PyCOLMAP reconstruction."""
    pycolmap = _require_pycolmap()
    reconstruction = pycolmap.Reconstruction()

    for point_idx in range(len(points3d)):
        reconstruction.add_point3D(points3d[point_idx], pycolmap.Track(), points_rgb[point_idx])

    camera = None
    for frame_idx in range(len(extrinsics)):
        if camera is None or not shared_camera:
            params = np.array(
                [
                    intrinsics[frame_idx][0, 0],
                    intrinsics[frame_idx][1, 1],
                    intrinsics[frame_idx][0, 2],
                    intrinsics[frame_idx][1, 2],
                ]
            )
            camera = pycolmap.Camera(
                model=camera_type,
                width=image_size[0],
                height=image_size[1],
                params=params,
                camera_id=frame_idx + 1,
            )
            reconstruction.add_camera(camera)

        c2w = extrinsics[frame_idx]
        w2c = np.linalg.inv(c2w)
        cam_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(w2c[:3, :3]), w2c[:3, 3])
        image = pycolmap.Image(
            id=frame_idx + 1,
            name=f"image_{frame_idx + 1}",
            camera_id=camera.camera_id,
            cam_from_world=cam_from_world,
        )

        points2d = []
        frame_point_indices = np.nonzero(points_xyf[:, 2].astype(np.int32) == frame_idx)[0]
        for point2d_idx, point3d_batch_idx in enumerate(frame_point_indices):
            point3d_id = point3d_batch_idx + 1
            points2d.append(pycolmap.Point2D(points_xyf[point3d_batch_idx, :2], point3d_id))
            reconstruction.points3D[point3d_id].track.add_element(frame_idx + 1, point2d_idx)

        try:
            image.points2D = pycolmap.ListPoint2D(points2d)
            image.registered = True
        except Exception:
            print(f"frame {frame_idx + 1} does not have any points")
            image.registered = False

        reconstruction.add_image(image)

    return reconstruction


def rename_and_rescale(
    reconstruction,
    image_paths: list[Path],
    original_coords: np.ndarray,
    image_size: tuple[int, int],
    shift_point2d_to_original_res: bool = False,
    shared_camera: bool = False,
):
    """Rename images and rescale cameras/points back to original image coordinates."""
    rescale_camera = True

    for image_id in reconstruction.images:
        image = reconstruction.images[image_id]
        camera = reconstruction.cameras[image.camera_id]
        image.name = image_paths[image_id - 1].name

        if rescale_camera:
            params = copy.deepcopy(camera.params)
            real_image_size = original_coords[image_id - 1, -2:]
            resize_ratios = real_image_size / image_size
            params = params * np.tile(resize_ratios, 2)
            params[-2:] = real_image_size / 2
            camera.params = params
            camera.width = int(real_image_size[0])
            camera.height = int(real_image_size[1])

        if shift_point2d_to_original_res:
            top_left = original_coords[image_id - 1, :2]
            for point2d in image.points2D:
                point2d.xy = (point2d.xy - top_left) * resize_ratios

        if shared_camera:
            rescale_camera = False

    return reconstruction
