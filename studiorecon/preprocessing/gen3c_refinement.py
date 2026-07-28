"""Reference-guided refinement for GEN3C supervision frames.

The original GEN3C frames are never modified. Refined training targets are
written to ``composite/gen3c_output/images_refined`` with the same filenames.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageFilter


DEFAULT_TIMESTEP = 100
DEFAULT_POSTPROCESS = "unsharp_mild"


def _gen3c_index(path: Path) -> int:
    try:
        return int(path.stem.split("_")[-1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Unexpected GEN3C frame name: {path.name}") from exc


def _discover_reference_views(images_dir: Path, train_views: list[int] | None) -> list[Path]:
    if train_views:
        refs = []
        for view_idx in train_views:
            matches = sorted(images_dir.glob(f"view_{view_idx}_00000.*"))
            if not matches:
                raise FileNotFoundError(f"Missing reference image for view_{view_idx}: {images_dir}/view_{view_idx}_00000.*")
            refs.append(matches[0])
        return refs

    candidates = sorted(images_dir.glob("view_*_00000.*"))
    if not candidates:
        raise FileNotFoundError(f"No raw t=0 reference images found in {images_dir}")

    def view_key(path: Path) -> int:
        try:
            return int(path.stem.split("_")[1])
        except (IndexError, ValueError):
            return 10**9

    return sorted(candidates, key=view_key)


def _nearest_reference(frame_index: int, references: list[Path], stride: int) -> tuple[int, Path]:
    anchors: list[tuple[int, Path]] = [(rank * stride, ref) for rank, ref in enumerate(references)]
    if len(references) > 1:
        anchors.append((len(references) * stride, references[0]))
    return min(anchors, key=lambda item: abs(frame_index - item[0]))


def _copy_refinement_inputs(
    gen3c_images_dir: Path,
    raw_images_dir: Path,
    work_input_dir: Path,
    work_reference_dir: Path,
    train_views: list[int] | None,
    reference_stride: int,
) -> list[dict[str, object]]:
    gen3c_frames = sorted(gen3c_images_dir.glob("gen3c_*.png"), key=_gen3c_index)
    if not gen3c_frames:
        raise FileNotFoundError(f"No GEN3C PNG frames found in {gen3c_images_dir}")

    references = _discover_reference_views(raw_images_dir, train_views)

    shutil.rmtree(work_input_dir, ignore_errors=True)
    shutil.rmtree(work_reference_dir, ignore_errors=True)
    work_input_dir.mkdir(parents=True, exist_ok=True)
    work_reference_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, object]] = []
    for frame in gen3c_frames:
        frame_index = _gen3c_index(frame)
        anchor_index, ref_path = _nearest_reference(frame_index, references, reference_stride)
        shutil.copy2(frame, work_input_dir / frame.name)
        shutil.copy2(ref_path, work_reference_dir / frame.name)
        manifest.append(
            {
                "frame": frame.name,
                "gen3c_index": frame_index,
                "reference": ref_path.name,
                "reference_anchor_index": anchor_index,
            }
        )
    return manifest


def _run_difix(
    input_dir: Path,
    reference_dir: Path,
    output_dir: Path,
    model_name: str,
    timestep: int,
    prompt: str,
    device: str,
    repo_root: Path,
    log_path: Path,
) -> None:
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_count = len(list(input_dir.glob("gen3c_*.png")))

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root), env.get("PYTHONPATH", "")])
    cmd = [
        sys.executable,
        "-m",
        "studiorecon.enhancement.recursive",
        "--input_frames_dir",
        str(input_dir),
        "--reference_dir",
        str(reference_dir),
        "--output_dir",
        str(output_dir),
        "--mode",
        "3",
        "--model_name",
        model_name,
        "--device",
        device,
        "--no_save_video",
        "--timestep",
        str(timestep),
        "--prompt",
        prompt,
        "--start_frame",
        "0",
        "--end_frame",
        str(frame_count),
        "--seed",
        "42",
    ]

    print(f"[gen3c-refine] Running Difix on {frame_count} frames; log={log_path}")
    with log_path.open("w", encoding="utf-8") as log_file:
        result = subprocess.run(cmd, cwd=repo_root, env=env, stdout=log_file, stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Difix refinement failed ({result.returncode}); see {log_path}")


def _postprocess(image: Image.Image, mode: str) -> Image.Image:
    if mode == "none":
        return image
    if mode == "unsharp_mild":
        return image.filter(ImageFilter.UnsharpMask(radius=1.2, percent=65, threshold=2))
    raise ValueError(f"Unsupported postprocess mode: {mode}")


def _materialize_refined_images(
    difix_dir: Path,
    output_dir: Path,
    input_manifest: list[dict[str, object]],
    postprocess: str,
) -> None:
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    difix_outputs = sorted(difix_dir.glob("frame_*.png"))
    if len(difix_outputs) != len(input_manifest):
        raise RuntimeError(f"Difix output count mismatch: expected {len(input_manifest)}, got {len(difix_outputs)}")

    for entry, difix_path in zip(input_manifest, difix_outputs):
        with Image.open(difix_path) as img:
            refined = _postprocess(img.convert("RGB"), postprocess)
            refined.save(output_dir / str(entry["frame"]))


def _manifest_complete(
    path: Path,
    expected_count: int,
    output_dir: Path,
    model_name: str,
    timestep: int,
    postprocess: str,
) -> bool:
    if not path.exists() or not output_dir.exists():
        return False
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if manifest.get("complete") is not True:
        return False
    if int(manifest.get("num_frames", -1)) != expected_count:
        return False
    if manifest.get("model_name") != model_name:
        return False
    if int(manifest.get("timestep", -1)) != timestep:
        return False
    if manifest.get("postprocess") != postprocess:
        return False
    return len(list(output_dir.glob("gen3c_*.png"))) == expected_count


def refine_gen3c(
    composite_path: Path,
    model_name: str,
    timestep: int = DEFAULT_TIMESTEP,
    postprocess: str = DEFAULT_POSTPROCESS,
    device: str = "cuda",
    train_views: list[int] | None = None,
    reference_stride: int = 120,
    force: bool = False,
) -> Path:
    composite_path = composite_path.resolve()
    repo_root = Path(__file__).resolve().parents[2]
    gen3c_root = composite_path / "gen3c_output"
    gen3c_images_dir = gen3c_root / "images"
    raw_images_dir = composite_path / "images"
    output_dir = gen3c_root / "images_refined"
    work_root = gen3c_root / "refinement_work" / f"difix_t{timestep}_{postprocess}"
    work_input_dir = work_root / "input"
    work_reference_dir = work_root / "reference"
    difix_dir = work_root / "difix_raw"
    log_path = work_root / "difix.log"
    manifest_path = gen3c_root / "refinement_manifest.json"

    expected_count = len(list(gen3c_images_dir.glob("gen3c_*.png")))
    if expected_count == 0:
        raise FileNotFoundError(f"No GEN3C frames found in {gen3c_images_dir}")
    if not force and _manifest_complete(manifest_path, expected_count, output_dir, model_name, timestep, postprocess):
        print(f"[gen3c-refine] Complete refined frames already exist: {output_dir}")
        return output_dir

    work_root.mkdir(parents=True, exist_ok=True)
    input_manifest = _copy_refinement_inputs(
        gen3c_images_dir=gen3c_images_dir,
        raw_images_dir=raw_images_dir,
        work_input_dir=work_input_dir,
        work_reference_dir=work_reference_dir,
        train_views=train_views,
        reference_stride=reference_stride,
    )
    _run_difix(
        input_dir=work_input_dir,
        reference_dir=work_reference_dir,
        output_dir=difix_dir,
        model_name=model_name,
        timestep=timestep,
        prompt="remove degradation",
        device=device,
        repo_root=repo_root,
        log_path=log_path,
    )
    _materialize_refined_images(difix_dir=difix_dir, output_dir=output_dir, input_manifest=input_manifest, postprocess=postprocess)

    manifest = {
        "complete": True,
        "method": "difix_reference_guided",
        "model_name": model_name,
        "timestep": timestep,
        "postprocess": postprocess,
        "num_frames": len(input_manifest),
        "source_images": str(gen3c_images_dir),
        "output_images": str(output_dir),
        "work_dir": str(work_root),
        "references": input_manifest,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[gen3c-refine] Wrote {len(input_manifest)} refined frames to {output_dir}")
    print(f"[gen3c-refine] Manifest: {manifest_path}")
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composite-path", "--composite_path", type=Path, required=True)
    parser.add_argument("--model-name", "--model_name", default="nvidia/difix_ref")
    parser.add_argument("--timestep", type=int, default=DEFAULT_TIMESTEP)
    parser.add_argument("--postprocess", choices=["none", "unsharp_mild"], default=DEFAULT_POSTPROCESS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-views", "--train_views", dest="train_views", type=int, nargs="*", default=None)
    parser.add_argument("--reference-stride", "--reference_stride", dest="reference_stride", type=int, default=120)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    refine_gen3c(
        composite_path=args.composite_path,
        model_name=args.model_name,
        timestep=args.timestep,
        postprocess=args.postprocess,
        device=args.device,
        train_views=args.train_views,
        reference_stride=args.reference_stride,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
