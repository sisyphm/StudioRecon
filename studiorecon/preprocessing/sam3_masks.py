"""Text-prompted mask generation with SAM3."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import ContextManager

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def _load_sam3(sam3_root: Path):
    sys.path.insert(0, str(sam3_root))
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    return build_sam3_image_model, Sam3Processor


class SAM3Masker:
    def __init__(self, gpu_id: int, sam3_root: Path, checkpoint_path: Path | None):
        self.device = f"cuda:{gpu_id}"
        torch.cuda.set_device(self.device)
        build_model, processor_cls = _load_sam3(sam3_root)
        if checkpoint_path and checkpoint_path.exists():
            self.model = build_model(checkpoint_path=str(checkpoint_path)).to(self.device)
        else:
            self.model = build_model().to(self.device)
        self.processor = processor_cls(self.model)

    def _autocast_context(self) -> ContextManager[None]:
        if self.device.startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def process(self, image_path: Path, output_path: Path, text_prompt: str, reverse_mask: bool) -> None:
        image = Image.open(image_path).convert("RGB")
        with torch.inference_mode(), self._autocast_context():
            state = self.processor.set_image(image)
            output = self.processor.set_text_prompt(state=state, prompt=text_prompt)
        masks = output.get("masks")

        has_detection = masks is not None and len(masks) > 0
        if masks is None or len(masks) == 0:
            width, height = image.size
            final_mask = np.zeros((height, width), dtype=bool)
        else:
            if isinstance(masks, list):
                masks = torch.stack(masks)
            final_mask = masks.any(dim=0).detach().cpu().numpy()
            if final_mask.ndim == 3:
                final_mask = final_mask.squeeze(0)
            final_mask = final_mask.astype(bool)

        h, w = final_mask.shape
        if not has_detection:
            rgba = np.full((h, w, 4), [0, 0, 0, 255], dtype=np.uint8)
        elif reverse_mask:
            rgba = np.full((h, w, 4), [255, 255, 255, 255], dtype=np.uint8)
            rgba[final_mask] = [0, 0, 0, 255]
        else:
            rgba = np.full((h, w, 4), [0, 0, 0, 255], dtype=np.uint8)
            rgba[final_mask] = [255, 255, 255, 255]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), rgba, [cv2.IMWRITE_PNG_COMPRESSION, 0])


def _images(input_dir: Path) -> list[Path]:
    if input_dir.is_file():
        return [input_dir]
    files: list[Path] = []
    for ext in IMAGE_EXTS:
        files.extend(input_dir.glob(f"*{ext}"))
        files.extend(input_dir.glob(f"*{ext.upper()}"))
    return sorted(files)


def _process_batch(
    gpu_id: int,
    gpu_label: str,
    batch: list[Path],
    output_dir: Path,
    text_prompt: str,
    reverse_mask: bool,
    sam3_root: Path,
    checkpoint_path: Path | None,
) -> None:
    masker = SAM3Masker(gpu_id=gpu_id, sam3_root=sam3_root, checkpoint_path=checkpoint_path)
    for image_path in tqdm(batch, desc=f"SAM3 GPU {gpu_label}"):
        output_path = output_dir / f"{image_path.stem}.png"
        masker.process(image_path, output_path, text_prompt, reverse_mask)


def run(
    input_dir: Path,
    output_dir: Path,
    text_prompt: str,
    gpus: str,
    reverse_mask: bool = False,
    sam3_root: Path = Path("third_party/sam3"),
    checkpoint_path: Path | None = None,
) -> None:
    images = _images(input_dir)
    if not images:
        raise FileNotFoundError(f"No images found in {input_dir}")

    gpu_labels = [x.strip() for x in gpus.split(",") if x.strip()]
    if not gpu_labels:
        raise ValueError("--gpus must contain at least one GPU id")

    output_dir.mkdir(parents=True, exist_ok=True)
    batch_size = len(images) // len(gpu_labels) + (1 if len(images) % len(gpu_labels) else 0)
    ctx = mp.get_context("spawn")

    with ProcessPoolExecutor(max_workers=len(gpu_labels), mp_context=ctx) as executor:
        futures = []
        for local_gpu_id, gpu_label in enumerate(gpu_labels):
            start = local_gpu_id * batch_size
            end = min((local_gpu_id + 1) * batch_size, len(images))
            batch = images[start:end]
            if batch:
                futures.append(
                    executor.submit(
                        _process_batch,
                        local_gpu_id,
                        gpu_label,
                        batch,
                        output_dir,
                        text_prompt,
                        reverse_mask,
                        sam3_root,
                        checkpoint_path,
                    )
                )
        for future in futures:
            future.result()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate StudioRecon human masks with SAM3.")
    parser.add_argument("--input-dir", "--input_dir", type=Path, required=True)
    parser.add_argument("--output-dir", "--output_dir", type=Path, required=True)
    parser.add_argument("--text-prompt", "--text_prompt", required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--reverse-mask", "--reverse_mask", action="store_true")
    parser.add_argument("--sam3-root", "--sam3_root", type=Path, default=Path("third_party/sam3"))
    parser.add_argument("--checkpoint-path", "--checkpoint_path", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        text_prompt=args.text_prompt,
        gpus=args.gpus,
        reverse_mask=args.reverse_mask,
        sam3_root=args.sam3_root,
        checkpoint_path=args.checkpoint_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
