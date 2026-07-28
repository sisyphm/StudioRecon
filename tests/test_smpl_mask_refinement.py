"""Safety-gate tests for bounded SMPL mask refinement."""

from __future__ import annotations

import unittest

from studiorecon.preprocessing.smpl_fitting.smpl_mask_refinement import (
    MaskRefinementConfig,
    _accept_candidate,
    _compose_refined_param,
)

try:
    import torch
except ModuleNotFoundError:
    torch = None


def _metrics(score: float, missed: int, recall: float, outside_ratio: float, area_ratio: float) -> dict:
    return {
        "aggregate": {
            "score": score,
            "missed_visible_pixels": missed,
            "visible_recall": recall,
            "outside_ratio": outside_ratio,
            "area_ratio": area_ratio,
        },
        "per_view": {
            "view_0/frame_00000": {
                "score": score,
                "missed_visible_pixels": missed,
                "outside_visible_guard_pixels": int(outside_ratio * 1000),
                "visible_recall": recall,
                "outside_ratio": outside_ratio,
                "area_ratio": area_ratio,
            }
        },
    }


class MaskRefinementSafetyTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "torch is required for parameter-bound checks")
    def test_compose_respects_configured_bounds(self) -> None:
        assert torch is not None
        base = torch.zeros(86)
        base[0] = 2.0
        config = MaskRefinementConfig(
            max_trans=0.05,
            max_scale_delta=0.10,
            max_root_delta=0.07,
            max_pose_delta=0.03,
            max_shape_delta=0.02,
        )

        refined = _compose_refined_param(
            base,
            raw_trans=torch.tensor([100.0, -100.0, 10.0]),
            raw_scale=torch.tensor([100.0]),
            raw_root=torch.tensor([100.0, -100.0, 10.0]),
            raw_pose=torch.full((69,), 100.0),
            raw_shape=torch.full((10,), 100.0),
            config=config,
        )

        self.assertLessEqual(float(torch.max(torch.abs(refined[1:4] - base[1:4]))), config.max_trans + 1e-6)
        self.assertLessEqual(abs(float(refined[0] / base[0] - 1.0)), config.max_scale_delta + 1e-6)
        self.assertLessEqual(float(torch.max(torch.abs(refined[4:7] - base[4:7]))), config.max_root_delta + 1e-6)
        self.assertLessEqual(float(torch.max(torch.abs(refined[7:76] - base[7:76]))), config.max_pose_delta + 1e-6)
        self.assertLessEqual(float(torch.max(torch.abs(refined[76:86] - base[76:86]))), config.max_shape_delta + 1e-6)

    def test_accepts_clear_hard_metric_improvement(self) -> None:
        config = MaskRefinementConfig(accept_min_score_improvement=20.0, accept_min_relative_improvement=0.0)
        accepted, reasons = _accept_candidate(
            optimize_info={
                "skipped": False,
                "pose_delta_norm": 0.1,
                "shape_delta_norm": 0.1,
                "stats_initial": {"keypoint_px": 8.0},
                "stats_final": {"keypoint_px": 8.5},
            },
            before=_metrics(score=500.0, missed=400, recall=0.70, outside_ratio=0.02, area_ratio=0.90),
            after=_metrics(score=430.0, missed=350, recall=0.76, outside_ratio=0.02, area_ratio=0.92),
            joint_shift={"mean_joint_shift_px": 2.0, "max_joint_shift_px": 10.0},
            config=config,
        )

        self.assertTrue(accepted, reasons)

    def test_rejects_candidate_that_grows_outside_mask(self) -> None:
        config = MaskRefinementConfig(accept_min_score_improvement=20.0, accept_min_relative_improvement=0.0)
        accepted, reasons = _accept_candidate(
            optimize_info={
                "skipped": False,
                "pose_delta_norm": 0.1,
                "shape_delta_norm": 0.1,
                "stats_initial": {"keypoint_px": 8.0},
                "stats_final": {"keypoint_px": 8.5},
            },
            before=_metrics(score=500.0, missed=400, recall=0.70, outside_ratio=0.02, area_ratio=0.90),
            after=_metrics(score=430.0, missed=350, recall=0.76, outside_ratio=0.13, area_ratio=0.92),
            joint_shift={"mean_joint_shift_px": 2.0, "max_joint_shift_px": 10.0},
            config=config,
        )

        self.assertFalse(accepted)
        self.assertTrue(any("outside_ratio_too_large" in reason for reason in reasons))

    def test_rejects_candidate_that_shrinks_too_much(self) -> None:
        config = MaskRefinementConfig(accept_min_score_improvement=20.0, accept_min_relative_improvement=0.0)
        accepted, reasons = _accept_candidate(
            optimize_info={
                "skipped": False,
                "pose_delta_norm": 0.1,
                "shape_delta_norm": 0.1,
                "stats_initial": {"keypoint_px": 8.0},
                "stats_final": {"keypoint_px": 8.5},
            },
            before=_metrics(score=500.0, missed=400, recall=0.70, outside_ratio=0.02, area_ratio=0.90),
            after=_metrics(score=430.0, missed=350, recall=0.76, outside_ratio=0.02, area_ratio=0.50),
            joint_shift={"mean_joint_shift_px": 2.0, "max_joint_shift_px": 10.0},
            config=config,
        )

        self.assertFalse(accepted)
        self.assertIn("view_0/frame_00000:too_small", reasons)


if __name__ == "__main__":
    unittest.main()
