"""Tests for raw-dataset ingestion into the StudioRecon scene layout."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from studiorecon.datasets.prepare import _calibration_key, _list_frames
from studiorecon.datasets.scenes import (
    DATASETS,
    FISHEYE_DATASETS,
    PINHOLE_DATASETS,
    SCENES,
    get_scene,
)


class SceneRegistryTests(unittest.TestCase):
    def test_registry_covers_the_evaluated_datasets(self) -> None:
        self.assertEqual(set(DATASETS), FISHEYE_DATASETS | PINHOLE_DATASETS)
        self.assertEqual(FISHEYE_DATASETS & PINHOLE_DATASETS, set())
        self.assertEqual({spec.dataset for spec in SCENES.values()}, set(DATASETS))

    def test_every_scene_selects_four_distinct_training_cameras(self) -> None:
        for name, spec in SCENES.items():
            with self.subTest(scene=name):
                self.assertEqual(len(spec.training_cams), 4)
                self.assertEqual(len(set(spec.training_cams)), 4)
                self.assertIn(spec.dataset, DATASETS)
                self.assertTrue(spec.source_subpath)

    def test_unknown_scene_lists_the_registered_ones(self) -> None:
        with self.assertRaises(KeyError) as ctx:
            get_scene("not_a_scene")
        self.assertIn("001_legoassemble", str(ctx.exception))


class FrameSelectionTests(unittest.TestCase):
    def _dir(self, names: list[str]) -> Path:
        tmp = Path(tempfile.mkdtemp())
        for name in names:
            (tmp / name).write_bytes(b"")
        return tmp

    def test_ignores_stray_artifacts_next_to_the_raw_sequence(self) -> None:
        # Mirrors the EgoHumans release: raw zero-padded .jpg frames sit beside
        # a smaller set of already-processed .png outputs, and `0.png` sorts
        # before `00001.jpg`, so it must not be picked as frame one.
        raw = [f"{i:05d}.jpg" for i in range(1, 6)]
        frames = _list_frames(self._dir(raw + ["0.png", "1.png"]), None)
        self.assertEqual([f.name for f in frames], raw)

    def test_orders_numerically_not_lexicographically(self) -> None:
        names = ["1.jpg", "2.jpg", "10.jpg", "20.jpg", "100.jpg"]
        frames = _list_frames(self._dir(names), None)
        self.assertEqual(
            [f.name for f in frames], ["1.jpg", "2.jpg", "10.jpg", "20.jpg", "100.jpg"]
        )

    def test_honors_the_frame_limit(self) -> None:
        names = [f"{i:05d}.jpg" for i in range(1, 200)]
        self.assertEqual(len(_list_frames(self._dir(names), 121)), 121)

    def test_non_numeric_and_unrelated_files_are_skipped(self) -> None:
        frames = _list_frames(self._dir(["00001.jpg", "notes.txt", "thumb.jpeg", "cover.jpg"]), None)
        self.assertEqual([f.name for f in frames], ["00001.jpg"])

    def test_empty_directory_returns_no_frames(self) -> None:
        self.assertEqual(_list_frames(self._dir([]), None), [])


class CalibrationKeyTests(unittest.TestCase):
    def test_exact_name_wins(self) -> None:
        self.assertEqual(_calibration_key({"04": None, "0004": None}, "04"), "04")

    def test_zero_padded_key_is_matched(self) -> None:
        # SelfCap: two-digit directories against four-digit calibration keys.
        self.assertEqual(_calibration_key({f"{i:04d}": None for i in range(24)}, "06"), "0006")

    def test_unmatched_camera_returns_none(self) -> None:
        self.assertIsNone(_calibration_key({"0000": None}, "99"))
        self.assertIsNone(_calibration_key({"0000": None}, "camX"))


if __name__ == "__main__":
    unittest.main()
