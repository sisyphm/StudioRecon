"""Geometry tests for GEN3C dense background initialization."""

from __future__ import annotations

import unittest

import numpy as np

from studiorecon.preprocessing.dense_background_init import (
    _keep_unoccupied_voxels,
    _project_points,
    _robust_depth_scale,
    _unproject_depth,
    _voxel_first,
)


class DenseBackgroundInitTests(unittest.TestCase):
    def test_project_unproject_round_trip_identity_camera(self) -> None:
        intrinsic = np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        rotation = np.eye(3, dtype=np.float32)
        center = np.zeros(3, dtype=np.float32)
        depth = np.full((5, 5), 2.0, dtype=np.float32)
        valid = np.zeros((5, 5), dtype=bool)
        valid[2, 2] = True
        image = np.zeros((5, 5, 3), dtype=np.uint8)
        image[2, 2] = [10, 20, 30]

        xyz, rgb = _unproject_depth(depth, image, valid, intrinsic, rotation, center, max_points=0, seed=0)
        self.assertEqual(xyz.shape, (1, 3))
        np.testing.assert_allclose(xyz[0], [0.0, 0.0, 2.0], atol=1e-6)
        np.testing.assert_array_equal(rgb[0], [10, 20, 30])

        ui, vi, projected_depth = _project_points(xyz, intrinsic, rotation, center, (5, 5))
        self.assertEqual(int(ui[0]), 2)
        self.assertEqual(int(vi[0]), 2)
        self.assertAlmostEqual(float(projected_depth[0]), 2.0)

    def test_robust_depth_scale_uses_reference_ratio(self) -> None:
        reference = np.full((8, 8), 6.0, dtype=np.float32)
        predicted = np.full((8, 8), 2.0, dtype=np.float32)
        valid = np.ones((8, 8), dtype=bool)
        scale, matches = _robust_depth_scale(reference, predicted, valid)
        self.assertIsNone(scale)
        self.assertEqual(matches, 64)

        reference = np.full((32, 32), 6.0, dtype=np.float32)
        predicted = np.full((32, 32), 2.0, dtype=np.float32)
        valid = np.ones((32, 32), dtype=bool)
        scale, matches = _robust_depth_scale(reference, predicted, valid)
        self.assertAlmostEqual(scale, 3.0)
        self.assertGreaterEqual(matches, 128)

    def test_voxel_first_preserves_first_point(self) -> None:
        xyz = np.array([[0.001, 0.0, 0.0], [0.002, 0.0, 0.0], [0.03, 0.0, 0.0]], dtype=np.float32)
        rgb = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]], dtype=np.uint8)
        out_xyz, out_rgb = _voxel_first(xyz, rgb, voxel_size=0.01)
        self.assertEqual(len(out_xyz), 2)
        np.testing.assert_array_equal(out_rgb[0], [1, 1, 1])

    def test_dense_points_only_fill_unoccupied_reference_voxels(self) -> None:
        reference = np.array([[0.001, 0.0, 0.0]], dtype=np.float32)
        dense = np.array([[0.002, 0.0, 0.0], [0.03, 0.0, 0.0]], dtype=np.float32)
        rgb = np.array([[2, 2, 2], [3, 3, 3]], dtype=np.uint8)
        out_xyz, out_rgb = _keep_unoccupied_voxels(dense, rgb, reference, voxel_size=0.01)
        self.assertEqual(len(out_xyz), 1)
        np.testing.assert_allclose(out_xyz[0], [0.03, 0.0, 0.0])
        np.testing.assert_array_equal(out_rgb[0], [3, 3, 3])


if __name__ == "__main__":
    unittest.main()
