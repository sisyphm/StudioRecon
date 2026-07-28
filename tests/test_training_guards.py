"""Tests for guards around reusing an experiment directory."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from studiorecon.training.train_gaussians import check_existing_outputs, existing_iterations


class ExistingIterationsTests(unittest.TestCase):
    def _experiment(self, iterations: list[int]) -> Path:
        root = Path(tempfile.mkdtemp()) / "exp_human"
        for it in iterations:
            (root / f"iteration_{it}").mkdir(parents=True)
        root.mkdir(parents=True, exist_ok=True)
        return root

    def test_lists_iterations_in_order(self) -> None:
        self.assertEqual(existing_iterations(self._experiment([3000, 1000, 10000])), [1000, 3000, 10000])

    def test_missing_directory_is_empty(self) -> None:
        self.assertEqual(existing_iterations(Path(tempfile.mkdtemp()) / "absent"), [])

    def test_non_numeric_directories_are_ignored(self) -> None:
        exp = self._experiment([1000])
        (exp / "iteration_final").mkdir()
        (exp / "training").mkdir()
        self.assertEqual(existing_iterations(exp), [1000])


class StaleOutputGuardTests(unittest.TestCase):
    def _experiment(self, iterations: list[int]) -> Path:
        root = Path(tempfile.mkdtemp()) / "exp_human"
        for it in iterations:
            d = root / f"iteration_{it}"
            d.mkdir(parents=True)
            (d / "checkpoint.pth").write_bytes(b"x")
        return root

    def _run(self, exp: Path, iterations: int, clear: bool) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            check_existing_outputs(exp, iterations, clear)
        return buffer.getvalue()

    def test_warns_when_a_higher_iteration_survives_a_shorter_rerun(self) -> None:
        # The case that silently mixed two runs: retraining to 5000 leaves a
        # 10000 directory that later loads pick up as "latest".
        exp = self._experiment([1000, 10000])
        output = self._run(exp, 5000, clear=False)
        self.assertIn("10000", output)
        self.assertIn("WARNING", output)
        self.assertTrue((exp / "iteration_10000").exists(), "warning must not delete anything")

    def test_silent_when_nothing_exceeds_this_run(self) -> None:
        exp = self._experiment([1000, 3000])
        self.assertEqual(self._run(exp, 5000, clear=False), "")

    def test_silent_on_a_fresh_experiment(self) -> None:
        fresh = Path(tempfile.mkdtemp()) / "exp_human"
        self.assertEqual(self._run(fresh, 5000, clear=False), "")

    def test_clear_removes_only_the_stale_iterations(self) -> None:
        exp = self._experiment([1000, 5000, 10000])
        self._run(exp, 5000, clear=True)
        self.assertFalse((exp / "iteration_10000").exists())
        self.assertTrue((exp / "iteration_5000").exists())
        self.assertTrue((exp / "iteration_1000").exists())

    def test_equal_iteration_is_not_stale(self) -> None:
        exp = self._experiment([5000])
        self._run(exp, 5000, clear=True)
        self.assertTrue((exp / "iteration_5000").exists())


if __name__ == "__main__":
    unittest.main()
