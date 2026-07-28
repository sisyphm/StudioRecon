"""CLI contract tests for the clean StudioRecon release."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "scenes" / "example.yaml"


def run_cmd(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=REPO_ROOT, text=True, capture_output=True, check=False)


class CliContractTests(unittest.TestCase):
    def test_full_pipeline_dry_run(self) -> None:
        result = run_cmd([sys.executable, "-m", "studiorecon.cli.main", "--config", str(CONFIG), "--dry-run"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[sparse-to-dense-view-synthesis:all] Commands:", result.stdout)
        self.assertIn("[multi-view-human-pose-estimation] Commands:", result.stdout)
        self.assertIn("[multi-view-smpl-fitting] Commands:", result.stdout)
        self.assertIn("[smpl-mask-refinement] Commands:", result.stdout)
        self.assertIn("[dense-background-initialization] Commands:", result.stdout)
        self.assertIn("[decoupled-gaussian-reconstruction] Commands:", result.stdout)
        self.assertNotIn("[render] Commands:", result.stdout)

    def test_single_substage_dry_run(self) -> None:
        result = run_cmd(
            [
                sys.executable,
                "-m",
                "studiorecon.cli.main",
                "--config",
                str(CONFIG),
                "--stage",
                "sparse-masks",
                "--dry-run",
            ]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[sparse-to-dense-view-synthesis:masks] Commands:", result.stdout)
        self.assertNotIn("[multi-view-human-pose-estimation] Commands:", result.stdout)

    def test_smpl_refine_stage_dry_run(self) -> None:
        result = run_cmd(
            [
                sys.executable,
                "-m",
                "studiorecon.cli.main",
                "--config",
                str(CONFIG),
                "--stage",
                "smpl-refine",
                "--dry-run",
            ]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[smpl-mask-refinement] Commands:", result.stdout)
        self.assertNotIn("[decoupled-gaussian-reconstruction] Commands:", result.stdout)

    def test_gen3c_refine_stage_dry_run(self) -> None:
        result = run_cmd(
            [
                sys.executable,
                "-m",
                "studiorecon.cli.main",
                "--config",
                str(CONFIG),
                "--stage",
                "sparse-gen3c-refine",
                "--dry-run",
            ]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[sparse-to-dense-view-synthesis:gen3c-refine] Commands:", result.stdout)
        self.assertIn("studiorecon.preprocessing.gen3c_refinement", result.stdout)
        self.assertIn("--model-name nvidia/difix_ref", result.stdout)
        self.assertIn("--timestep 100", result.stdout)
        self.assertNotIn("[decoupled-gaussian-reconstruction] Commands:", result.stdout)

    def test_gaussian_split_stages_dry_run(self) -> None:
        background = run_cmd(
            [
                sys.executable,
                "-m",
                "studiorecon.cli.main",
                "--config",
                str(CONFIG),
                "--stage",
                "gaussian-background",
                "--dry-run",
            ]
        )
        self.assertEqual(background.returncode, 0, background.stderr)
        self.assertIn("[decoupled-gaussian-reconstruction:background] Commands:", background.stdout)
        self.assertIn("--phase background", background.stdout)
        self.assertNotIn("--phase human", background.stdout)
        self.assertNotIn("--use_bg_augmentation", background.stdout)

        human = run_cmd(
            [
                sys.executable,
                "-m",
                "studiorecon.cli.main",
                "--config",
                str(CONFIG),
                "--stage",
                "gaussian-human",
                "--dry-run",
            ]
        )
        self.assertEqual(human.returncode, 0, human.stderr)
        self.assertIn("[decoupled-gaussian-reconstruction:human] Commands:", human.stdout)
        self.assertIn("--phase human", human.stdout)
        self.assertIn("--human-smpl-refinement", human.stdout)
        self.assertNotIn("--phase background", human.stdout)

    def test_dense_background_init_stage_dry_run(self) -> None:
        result = run_cmd(
            [
                sys.executable,
                "-m",
                "studiorecon.cli.main",
                "--config",
                str(CONFIG),
                "--stage",
                "dense-background-init",
                "--dry-run",
            ]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[dense-background-initialization] Commands:", result.stdout)
        self.assertIn("studiorecon.preprocessing.dense_background_init", result.stdout)
        self.assertNotIn("[decoupled-gaussian-reconstruction] Commands:", result.stdout)

    def test_final_difix_enhancement_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            render_dir = root / "renders"
            reference_dir = root / "scene" / "video" / "view_0"
            render_dir.mkdir(parents=True)
            reference_dir.mkdir(parents=True)
            input_video = render_dir / "orbit_05000.mp4"
            input_video.write_bytes(b"placeholder")
            (reference_dir / "00000.jpg").write_bytes(b"placeholder")

            result = run_cmd(
                [
                    sys.executable,
                    "-m",
                    "studiorecon.enhancement.difix_final",
                    "--input-video",
                    str(input_video),
                    "--reference-dir",
                    str(reference_dir),
                    "--output-dir",
                    str(root / "enhanced"),
                    "--dry-run",
                ]
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("studiorecon.enhancement.recursive", result.stdout)
            self.assertIn("--timestep 180", result.stdout)
            self.assertIn("--input_inject_alpha 0.5", result.stdout)
            self.assertIn("--inject_frames 3", result.stdout)
            self.assertIn("--simple_mode", result.stdout)
            self.assertIn("orbit_05000_refined.mp4", result.stdout)

    def test_command_help_is_import_light(self) -> None:
        modules = [
            "studiorecon.preprocessing.pi3_reconstruction",
            "studiorecon.preprocessing.align_video_depths",
            "studiorecon.preprocessing.dense_background_init",
            "studiorecon.enhancement.difix_final",
            "studiorecon.preprocessing.gen3c_refinement",
            "studiorecon.preprocessing.pose.merge_multiview",
            "studiorecon.preprocessing.smpl_fitting.fit",
            "studiorecon.preprocessing.smpl_fitting.mask_refine",
            "studiorecon.training.train_gaussians",
        ]
        for module in modules:
            with self.subTest(module=module):
                result = run_cmd([sys.executable, "-m", module, "--help"])
                self.assertEqual(result.returncode, 0, f"{module}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
