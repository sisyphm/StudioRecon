"""Run one GEN3C multiview trajectory segment from a StudioRecon NPZ."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cosmos_predict1.diffusion.inference.cache_3d import Cache3D_BufferSelector
from cosmos_predict1.diffusion.inference.gen3c_pipeline import Gen3cPipeline
from cosmos_predict1.diffusion.inference.inference_utils import add_common_arguments
from cosmos_predict1.utils import log, misc
from cosmos_predict1.utils.io import read_prompts_from_file, save_video


torch.enable_grad(False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--prompt_upsampler_dir", default="Pixtral-12B")
    parser.add_argument("--npz_path", required=True)
    parser.add_argument("--trajectory_path", required=True)
    parser.add_argument("--trajectory_start_idx", type=int, default=0)
    parser.add_argument("--num_views", type=int, default=4)
    parser.add_argument("--reference_view_idx", type=int, default=0)
    parser.add_argument("--top_k_views", type=int, default=None)
    parser.add_argument("--filter_points_threshold", type=float, default=0.05)
    parser.add_argument("--foreground_masking", action="store_true")
    parser.add_argument("--sequential_view_processing", action="store_true")
    parser.add_argument("--save_buffer", action="store_true")
    return parser.parse_args()


def _load_npz(npz_path: str, num_views: int):
    data = np.load(npz_path)
    required = ["images_key_frames", "depth_key_frames", "mask_key_frames", "K_key_frames", "w2cs_key_frames"]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"Missing required GEN3C NPZ keys in {npz_path}: {missing}")

    images = torch.from_numpy(data["images_key_frames"].astype(np.float32))
    depths = torch.from_numpy(data["depth_key_frames"].astype(np.float32))
    masks = torch.from_numpy(data["mask_key_frames"].astype(np.float32))
    intrinsics = torch.from_numpy(data["K_key_frames"].astype(np.float32))
    w2cs = torch.from_numpy(data["w2cs_key_frames"].astype(np.float32))

    time_steps, npz_views = images.shape[:2]
    if npz_views != num_views:
        log.warning(f"NPZ contains {npz_views} views, but num_views={num_views}; using NPZ view count")
    if depths.shape[:2] != (time_steps, npz_views) or masks.shape[:2] != (time_steps, npz_views):
        raise ValueError(f"GEN3C NPZ shape mismatch: images={images.shape}, depths={depths.shape}, masks={masks.shape}")
    if w2cs.shape[0] != npz_views or intrinsics.shape[0] != npz_views:
        raise ValueError(f"Camera shape mismatch: w2cs={w2cs.shape}, intrinsics={intrinsics.shape}")

    log.info(f"Loaded GEN3C NPZ: time_steps={time_steps}, views={npz_views}, height={images.shape[3]}, width={images.shape[4]}")
    return images, depths, masks, w2cs, intrinsics


def _load_trajectory(args: argparse.Namespace, device: torch.device, intrinsics_n33: torch.Tensor, num_views: int):
    data = np.load(args.trajectory_path)
    if "w2cs_all" not in data:
        raise KeyError(f"trajectory_path must contain w2cs_all: {args.trajectory_path}")

    w2cs_all = data["w2cs_all"]
    Ks_all = data["Ks_all"] if "Ks_all" in data else None
    start = args.trajectory_start_idx
    end = start + args.num_video_frames
    if start < 0 or start >= len(w2cs_all) or end > len(w2cs_all):
        raise ValueError(f"Trajectory slice [{start}:{end}] is outside length {len(w2cs_all)}")

    auto_reference_view = (start // 120) % num_views
    if args.reference_view_idx != auto_reference_view:
        log.info(f"Auto-selecting reference_view_idx={auto_reference_view} from trajectory_start_idx={start}")
        args.reference_view_idx = auto_reference_view

    generated_w2cs = torch.tensor(w2cs_all[start:end], dtype=torch.float32, device=device).unsqueeze(0)
    if Ks_all is not None:
        generated_intrinsics = torch.tensor(Ks_all[start:end], dtype=torch.float32, device=device).unsqueeze(0)
    else:
        reference_intrinsics = intrinsics_n33[args.reference_view_idx].unsqueeze(0).unsqueeze(0)
        generated_intrinsics = reference_intrinsics.repeat(1, args.num_video_frames, 1, 1)

    log.info(f"Loaded trajectory segment [{start}:{end}]")
    return generated_w2cs, generated_intrinsics


def _save_buffer_video(all_rendered_warps: list[torch.Tensor], generated_video: np.ndarray, args: argparse.Namespace):
    squeezed_warps = [tensor.squeeze(0) for tensor in all_rendered_warps]
    if not squeezed_warps:
        return generated_video, args.width

    max_views = max(tensor.shape[1] for tensor in squeezed_warps)
    padded = []
    for tensor in squeezed_warps:
        pad_views = max_views - tensor.shape[1]
        padded.append(F.pad(tensor, (0, 0, 0, 0, 0, 0, 0, pad_views, 0, 0), mode="constant", value=-1.0))

    warps = torch.cat(padded, dim=0)
    time_steps, _, channels, height, width = warps.shape
    stacked = warps.permute(0, 2, 3, 1, 4).contiguous().view(time_steps, channels, height, max_views * width)
    stacked = ((stacked * 0.5 + 0.5) * 255.0).cpu().numpy().astype(np.uint8)
    stacked = np.transpose(stacked, (0, 2, 3, 1))
    return np.concatenate([stacked, generated_video], axis=2), args.width * (1 + max_views)


def run(args: argparse.Namespace) -> None:
    if args.prompt is None:
        args.prompt = ""
    args.disable_guardrail = True
    args.disable_prompt_upsampler = True

    if args.num_video_frames is None or (args.num_video_frames - 1) % 120 != 0:
        raise ValueError("num_video_frames must be 121, 241, 361, ...")

    misc.set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    process_group = None
    if args.num_gpus > 1:
        from megatron.core import parallel_state
        from cosmos_predict1.utils import distributed

        distributed.init()
        parallel_state.initialize_model_parallel(context_parallel_size=args.num_gpus)
        process_group = parallel_state.get_context_parallel_group()

    pipeline = Gen3cPipeline(
        inference_type="video2world",
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_name="Gen3C-Cosmos-7B",
        prompt_upsampler_dir=args.prompt_upsampler_dir,
        enable_prompt_upsampler=not args.disable_prompt_upsampler,
        offload_network=args.offload_diffusion_transformer,
        offload_tokenizer=args.offload_tokenizer,
        offload_text_encoder_model=args.offload_text_encoder_model,
        offload_prompt_upsampler=args.offload_prompt_upsampler,
        offload_guardrail_models=args.offload_guardrail_models,
        disable_guardrail=args.disable_guardrail,
        disable_prompt_encoder=args.disable_prompt_encoder,
        guidance=args.guidance,
        num_steps=args.num_steps,
        height=args.height,
        width=args.width,
        fps=args.fps,
        num_video_frames=121,
        seed=args.seed,
    )

    if args.num_gpus > 1:
        pipeline.model.net.enable_context_parallel(process_group)

    images_tnchw, depths_tn1hw, masks_tn1hw, w2cs_n44, intrinsics_n33 = _load_npz(args.npz_path, args.num_views)
    images_tnchw = images_tnchw.to(device)
    depths_tn1hw = depths_tn1hw.to(device)
    masks_tn1hw = masks_tn1hw.to(device)
    w2cs_n44 = w2cs_n44.to(device)
    intrinsics_n33 = intrinsics_n33.to(device)

    num_input_frames = images_tnchw.shape[0]
    num_views = images_tnchw.shape[1]
    w2cs_tn44 = w2cs_n44.unsqueeze(0).expand(num_input_frames, -1, -1, -1)
    intrinsics_tn33 = intrinsics_n33.unsqueeze(0).expand(num_input_frames, -1, -1, -1)

    cache = Cache3D_BufferSelector(
        frame_buffer_max=args.top_k_views or num_views,
        input_image=images_tnchw,
        input_depth=depths_tn1hw,
        input_mask=masks_tn1hw,
        input_w2c=w2cs_tn44,
        input_intrinsics=intrinsics_tn33,
        filter_points_threshold=args.filter_points_threshold,
        input_format=["F", "N", "C", "H", "W"],
        foreground_masking=args.foreground_masking,
    )
    generated_w2cs, generated_intrinsics = _load_trajectory(args, device, intrinsics_n33, num_views)

    prompts = read_prompts_from_file(args.batch_input_path) if args.batch_input_path else [{"prompt": args.prompt}]
    sample_n_frames = pipeline.model.chunk_size

    for idx, input_dict in enumerate(prompts):
        prompt = input_dict.get("prompt", "")
        rendered_warp_images, rendered_warp_masks = cache.render_cache(
            generated_w2cs[:, :sample_n_frames],
            generated_intrinsics[:, :sample_n_frames],
            start_frame_idx=0,
        )
        rendered_warps = [rendered_warp_images.clone().cpu()] if args.save_buffer else []
        seed_image = images_tnchw[0, args.reference_view_idx].unsqueeze(0).unsqueeze(2)

        generated = pipeline.generate(
            prompt=prompt,
            image_path=seed_image,
            negative_prompt=args.negative_prompt,
            rendered_warp_images=rendered_warp_images,
            rendered_warp_masks=rendered_warp_masks,
        )
        if generated is None:
            log.critical("Guardrail blocked video2world generation")
            continue
        video, _ = generated

        num_ar_iterations = (generated_w2cs.shape[1] - 1) // (sample_n_frames - 1)
        for ar_idx in range(1, num_ar_iterations):
            start = ar_idx * (sample_n_frames - 1)
            end = start + sample_n_frames
            rendered_warp_images, rendered_warp_masks = cache.render_cache(
                generated_w2cs[:, start:end],
                generated_intrinsics[:, start:end],
                start_frame_idx=min(start, num_input_frames - 1),
            )
            if args.save_buffer:
                rendered_warps.append(rendered_warp_images[:, 1:].clone().cpu())

            last_frame = torch.tensor(video[-1], device=device).permute(2, 0, 1) / 255.0
            seed_image = last_frame.unsqueeze(0).unsqueeze(2) * 2 - 1
            generated = pipeline.generate(
                prompt=prompt,
                image_path=seed_image,
                negative_prompt=args.negative_prompt,
                rendered_warp_images=rendered_warp_images,
                rendered_warp_masks=rendered_warp_masks,
            )
            next_video, _ = generated
            video = np.concatenate([video, next_video[1:]], axis=0)

        output_video, output_width = _save_buffer_video(rendered_warps, video, args) if args.save_buffer else (video, args.width)
        is_rank0 = (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0
        if is_rank0:
            name = str(idx) if args.batch_input_path else args.video_save_name
            path = Path(args.video_save_folder) / f"{name}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_video(
                video=output_video,
                fps=args.fps,
                H=args.height,
                W=output_width,
                video_save_quality=5,
                video_save_path=str(path),
            )
            log.info(f"Saved video to {path}")
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

    if args.num_gpus > 1:
        from megatron.core import parallel_state
        import torch.distributed as dist

        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def main() -> int:
    run(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
