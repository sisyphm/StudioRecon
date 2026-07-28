"""Tests for trajectory rendering CLI contracts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from studiorecon.rendering.render import (
    DEFAULT_TRAJECTORIES,
    TRAJECTORIES,
    _resolve_iteration,
    build_parser,
)


class TrajectoryRegistryTests(unittest.TestCase):
    def test_every_trajectory_maps_to_a_renderer_type_and_description(self) -> None:
        # These strings are passed straight to render_full_video, which raises on
        # anything it does not recognise.
        known_types = {"gt", "wave", "circle", "fix", "fix_circle", "mean", "mean_circle"}
        for name, (render_type, description) in TRAJECTORIES.items():
            with self.subTest(trajectory=name):
                self.assertIn(render_type, known_types)
                self.assertTrue(description.strip())

    def test_renderer_types_are_unique(self) -> None:
        types = [render_type for render_type, _ in TRAJECTORIES.values()]
        self.assertEqual(len(types), len(set(types)))

    def test_defaults_are_registered(self) -> None:
        for name in DEFAULT_TRAJECTORIES:
            self.assertIn(name, TRAJECTORIES)


class EnhanceDefaultTests(unittest.TestCase):
    def _parse(self, extra: list[str]):
        base = [
            "--scene-data", "data/s",
            "--scene-work", "work/s",
            "--scene-output", "outputs/s",
            "--experiment", "exp",
        ]
        return build_parser().parse_args(base + extra)

    def test_enhancement_is_on_by_default(self) -> None:
        self.assertTrue(self._parse([]).enhance)

    def test_no_enhance_disables_it(self) -> None:
        self.assertFalse(self._parse(["--no-enhance"]).enhance)

    def test_default_trajectories_are_used_when_unspecified(self) -> None:
        self.assertEqual(tuple(self._parse([]).trajectory), DEFAULT_TRAJECTORIES)


class IterationResolutionTests(unittest.TestCase):
    def _experiment(self, iterations: list[int], with_checkpoint: bool = True) -> tuple[Path, str]:
        root = Path(tempfile.mkdtemp())
        exp = "demo_human"
        for it in iterations:
            d = root / exp / f"iteration_{it}"
            d.mkdir(parents=True)
            if with_checkpoint:
                (d / "checkpoint.pth").write_bytes(b"x")
        return root, exp

    def test_latest_iteration_is_chosen_by_default(self) -> None:
        root, exp = self._experiment([1000, 5000, 10000])
        self.assertEqual(_resolve_iteration(root, exp, None), 10000)

    def test_explicit_iteration_is_honored(self) -> None:
        root, exp = self._experiment([1000, 5000, 10000])
        self.assertEqual(_resolve_iteration(root, exp, 5000), 5000)

    def test_missing_iteration_is_rejected_with_the_available_list(self) -> None:
        root, exp = self._experiment([1000, 5000])
        with self.assertRaises(FileNotFoundError) as ctx:
            _resolve_iteration(root, exp, 7000)
        self.assertIn("5000", str(ctx.exception))

    def test_iterations_without_a_checkpoint_are_ignored(self) -> None:
        root, exp = self._experiment([1000], with_checkpoint=False)
        with self.assertRaises(FileNotFoundError):
            _resolve_iteration(root, exp, None)

    def test_missing_experiment_directory_is_reported(self) -> None:
        root = Path(tempfile.mkdtemp())
        with self.assertRaises(FileNotFoundError) as ctx:
            _resolve_iteration(root, "absent_human", None)
        self.assertIn("absent_human", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
