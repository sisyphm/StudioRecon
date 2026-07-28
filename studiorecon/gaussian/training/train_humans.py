# ruff: noqa: E402
import importlib
numpy = importlib.import_module('numpy')
numpy.float = numpy.float32
numpy.int = numpy.int32
numpy.bool = numpy.bool_
numpy.unicode = numpy.str_  # numpy.unicode_ was removed in NumPy 2.0
numpy.complex = numpy.complex128  # numpy.complex_ was removed in NumPy 2.0
numpy.object = numpy.object_
numpy.str = numpy.dtype.str

import os
import sys
import torch
import pandas
import cv2
import numpy as np

from tqdm import tqdm
from pathlib import Path
from typing import List
from random import randint
from argparse import ArgumentParser

from studiorecon.config.gaussian_training import ModelParams, PipelineParams, OptimizationParams, HumanOptimizationParams

from studiorecon.gaussian.rendering.gaussian_renderer import composite_render
from studiorecon.gaussian.rendering.renderer_wrapper import render_full_video, render_full_canonical, render_canonical_images, render_deform_images, render_log_images
from studiorecon.data.composite_loader import load_composite_data
from studiorecon.gaussian.deformation.deform_branch import DeformModel, get_residuals

from studiorecon.utils.general_utils import safe_state
from studiorecon.utils.loss_utils import l1_loss, ssim, denisty_reg_loss

CLIP_HIGH_RENDERED_RGB = True

def compute_gen3c_view_weight(fname: str, gt_boost: float = 2.0, n_total_views: int = 481) -> float:
    """Boost loss weight for views near GT cameras."""
    # Original GT input views get maximum weight (5x)
    if fname.startswith('gt_'):
        return 1.0 + gt_boost * 2  # Double GT boost for real input views
    # Derive GT positions from total view count: N input views at multiples of 120
    num_input_views = max(1, (n_total_views - 1) // 120) if n_total_views > 4 else n_total_views
    gt_indices = [i * 120 for i in range(num_input_views)]
    n_views, max_dist = n_total_views, 60
    try:
        view_idx = int(fname.split("_")[-1])
    except ValueError:
        return 1.0
    min_dist = min(min(abs(view_idx - gt), n_views - abs(view_idx - gt)) for gt in gt_indices)
    proximity = 0.5 * (1 + np.cos(np.pi * min(min_dist, max_dist) / max_dist))
    return 1.0 + gt_boost * proximity


def _background_viewspace_points(viewspace_point_tensor):
    if isinstance(viewspace_point_tensor, (list, tuple)):
        if len(viewspace_point_tensor) == 0:
            return None
        return viewspace_point_tensor[-1]
    return viewspace_point_tensor


def _background_gaussian_cap(scene_gaussians, opt):
    configured_cap = max(0, int(getattr(opt, "max_background_gaussians", 1_000_000)))
    initial_points = int(getattr(scene_gaussians, "background_initial_points", scene_gaussians.get_n_points))
    if configured_cap <= 0:
        return None
    return max(initial_points, configured_cap)


def _adaptive_background_densify_threshold(scene_gaussians, opt):
    fraction = float(getattr(opt, "background_densify_fraction", 0.2))
    fraction = min(max(fraction, 0.0), 1.0)
    base_threshold = float(opt.densify_grad_threshold)
    if fraction <= 0.0:
        return float("inf")

    with torch.no_grad():
        grads = scene_gaussians.xyz_gradient_accum / scene_gaussians.denom
        grads = torch.nan_to_num(grads.squeeze(-1), nan=0.0, posinf=0.0, neginf=0.0)
        valid = grads[scene_gaussians.denom.squeeze(-1) > 0]
        valid = valid[valid > 0]
        if valid.numel() == 0:
            return base_threshold

        keep_count = max(1, int(valid.numel() * fraction))
        if keep_count >= valid.numel():
            return base_threshold

        top_values = torch.topk(valid, keep_count, largest=True, sorted=True).values
        return max(base_threshold, float(top_values[-1].detach().cpu()))


def _prune_background_to_cap(scene_gaussians, max_gaussians):
    excess = scene_gaussians.get_n_points - max_gaussians
    if excess <= 0:
        return 0

    with torch.no_grad():
        opacity = torch.nan_to_num(
            scene_gaussians.get_opacity.squeeze(-1),
            nan=-1.0,
            posinf=1.0,
            neginf=-1.0,
        )
        prune_indices = torch.topk(opacity, k=excess, largest=False, sorted=False).indices
        prune_mask = torch.zeros(
            scene_gaussians.get_n_points,
            dtype=torch.bool,
            device=opacity.device,
        )
        prune_mask[prune_indices] = True

    scene_gaussians.prune_points(prune_mask)
    return excess


def _human_smpl_refinement_active(dataset, iteration: int) -> bool:
    if not bool(getattr(dataset, "human_smpl_refinement", False)):
        return False
    start = int(getattr(dataset, "human_smpl_refinement_start", 0))
    stop = int(getattr(dataset, "human_smpl_refinement_stop", 0))
    if iteration < start:
        return False
    return stop <= 0 or iteration <= stop


def _num_temporal_controls(n_frames: int, interval: int) -> int:
    interval = max(int(interval), 1)
    return max(1, (max(n_frames - 1, 0) + interval - 1) // interval + 1)


def _make_temporal_controls(reference: torch.Tensor, interval: int) -> torch.nn.Parameter:
    n_controls = _num_temporal_controls(reference.shape[0], interval)
    return torch.nn.Parameter(torch.zeros((n_controls, reference.shape[1]), device=reference.device, dtype=reference.dtype))


def _interpolate_temporal_controls(controls: torch.Tensor, n_frames: int, interval: int) -> torch.Tensor:
    if n_frames <= 0:
        return controls[:0]
    if controls.shape[0] == 1:
        return controls.expand(n_frames, -1)

    interval = max(int(interval), 1)
    frame_pos = torch.arange(n_frames, device=controls.device, dtype=controls.dtype) / float(interval)
    lower = torch.floor(frame_pos).long().clamp(max=controls.shape[0] - 1)
    upper = (lower + 1).clamp(max=controls.shape[0] - 1)
    weight = (frame_pos - lower.to(frame_pos.dtype)).unsqueeze(-1)
    return controls[lower] * (1.0 - weight) + controls[upper] * weight


def _materialize_low_frequency_smpl(people_infos, dataset, detach: bool = False):
    updated_people_infos = []
    for person_info in people_infos:
        init_translation = person_info.misc.get("init_smpl_translation")
        init_pose = person_info.misc.get("init_smpl_pose")
        if init_translation is None or init_pose is None:
            updated_people_infos.append(person_info)
            continue

        smpl_translation = init_translation
        translation_controls = person_info.misc.get("smpl_translation_controls")
        if translation_controls is not None:
            interval = int(person_info.misc.get("smpl_translation_control_interval", 4))
            translation_delta = _interpolate_temporal_controls(translation_controls, init_translation.shape[0], interval)
            smpl_translation = init_translation + translation_delta

        smpl_pose = init_pose
        pose_controls = person_info.misc.get("smpl_pose_controls")
        if pose_controls is not None:
            interval = int(person_info.misc.get("smpl_pose_control_interval", 8))
            pose_delta = _interpolate_temporal_controls(pose_controls, init_pose.shape[0], interval)
            smpl_pose = init_pose + pose_delta

        if detach:
            smpl_translation = smpl_translation.detach()
            smpl_pose = smpl_pose.detach()

        updated_people_infos.append(
            person_info._replace(
                smpl_global_poses=smpl_translation,
                smpl_local_poses=smpl_pose,
            )
        )
    return updated_people_infos


def _zero_low_frequency_smpl_optimizers(people_infos) -> None:
    for person_info in people_infos:
        for key in ("smpl_translation_control_optimizer", "smpl_pose_control_optimizer"):
            optimizer = person_info.misc.get(key)
            if optimizer is not None:
                optimizer.zero_grad()


def _step_low_frequency_smpl_optimizers(people_infos, dataset, active: bool) -> None:
    for person_info in people_infos:
        for key in ("smpl_translation_control_optimizer", "smpl_pose_control_optimizer"):
            optimizer = person_info.misc.get(key)
            if optimizer is None:
                continue
            if active:
                optimizer.step()
            optimizer.zero_grad()
    if active:
        _clamp_human_smpl_refinement(people_infos, dataset)


def _setup_human_smpl_refinement(people_infos, dataset, opt, is_human_phase: bool) -> bool:
    enabled = is_human_phase and bool(getattr(dataset, "human_smpl_refinement", False))
    if not enabled:
        return False

    refine_translation = bool(getattr(dataset, "human_smpl_refine_translation", True))
    refine_pose = bool(getattr(dataset, "human_smpl_refine_pose", True))
    if not (refine_translation or refine_pose):
        print("[human-smpl] Refinement requested but all parameter groups are disabled")
        return False

    print("[human-smpl] Enabled low-frequency SMPL refinement during human Gaussian training")
    print(f"  active iterations: {getattr(dataset, 'human_smpl_refinement_start', 0)} -> {getattr(dataset, 'human_smpl_refinement_stop', 0) or 'end'}")
    print(f"  translation={refine_translation}, pose={refine_pose}")

    for person_info in people_infos:
        person_info.misc["init_smpl_translation"] = person_info.smpl_global_poses.detach().clone()
        person_info.misc["init_smpl_pose"] = person_info.smpl_local_poses.detach().clone()

        if refine_translation:
            interval = max(int(getattr(dataset, "human_smpl_translation_control_interval", 4)), 1)
            controls = _make_temporal_controls(person_info.misc["init_smpl_translation"], interval)
            person_info.misc["smpl_translation_controls"] = controls
            person_info.misc["smpl_translation_control_interval"] = interval
            person_info.misc["smpl_translation_control_optimizer"] = torch.optim.Adam(
                [controls], lr=float(getattr(opt, "human_smpl_translation_lr", 1e-5))
            )
        if refine_pose:
            interval = max(int(getattr(dataset, "human_smpl_pose_control_interval", 8)), 1)
            controls = _make_temporal_controls(person_info.misc["init_smpl_pose"], interval)
            person_info.misc["smpl_pose_controls"] = controls
            person_info.misc["smpl_pose_control_interval"] = interval
            person_info.misc["smpl_pose_control_optimizer"] = torch.optim.Adam(
                [controls], lr=float(getattr(opt, "human_smpl_pose_lr", 2e-6))
            )

    return True


def _normalized_delta_loss(current: torch.Tensor, initial: torch.Tensor, max_delta: float) -> torch.Tensor:
    denom = max(float(max_delta), 1e-8)
    return ((current - initial) / denom).pow(2).mean()


def _normalized_smooth_loss(current: torch.Tensor, initial: torch.Tensor, max_delta: float) -> torch.Tensor:
    if current.ndim == 0 or current.shape[0] <= 1:
        return current.new_tensor(0.0)
    denom = max(float(max_delta), 1e-8)
    delta = (current - initial) / denom
    return (delta[1:] - delta[:-1]).pow(2).mean()


def _normalized_acceleration_loss(current: torch.Tensor, initial: torch.Tensor, max_delta: float) -> torch.Tensor:
    if current.ndim == 0 or current.shape[0] <= 2:
        return current.new_tensor(0.0)
    denom = max(float(max_delta), 1e-8)
    delta = (current - initial) / denom
    acceleration = delta[2:] - 2.0 * delta[1:-1] + delta[:-2]
    return acceleration.pow(2).mean()


def _human_smpl_refinement_loss(people_infos, dataset, opt, iteration: int) -> torch.Tensor:
    device = people_infos[0].smpl_global_poses.device if people_infos else "cuda"
    loss = torch.tensor(0.0, device=device)
    if not _human_smpl_refinement_active(dataset, iteration):
        return loss

    prior_weight = float(getattr(opt, "lambda_human_smpl_prior", 10.0))
    smooth_weight = float(getattr(opt, "lambda_human_smpl_smooth", 1.0))
    acceleration_weight = float(getattr(opt, "lambda_human_smpl_acceleration", 10.0))
    max_translation = float(getattr(dataset, "human_smpl_max_translation_delta", 0.04))
    max_pose = float(getattr(dataset, "human_smpl_max_pose_delta", 0.08))

    for person_info in people_infos:
        if "init_smpl_translation" not in person_info.misc:
            continue
        has_translation_controls = person_info.misc.get("smpl_translation_controls") is not None
        has_pose_controls = person_info.misc.get("smpl_pose_controls") is not None
        if bool(getattr(dataset, "human_smpl_refine_translation", True)) and has_translation_controls:
            init = person_info.misc["init_smpl_translation"]
            loss = loss + prior_weight * _normalized_delta_loss(person_info.smpl_global_poses, init, max_translation)
            loss = loss + smooth_weight * _normalized_smooth_loss(person_info.smpl_global_poses, init, max_translation)
            loss = loss + acceleration_weight * _normalized_acceleration_loss(person_info.smpl_global_poses, init, max_translation)
        if bool(getattr(dataset, "human_smpl_refine_pose", True)) and has_pose_controls:
            init = person_info.misc["init_smpl_pose"]
            loss = loss + prior_weight * _normalized_delta_loss(person_info.smpl_local_poses, init, max_pose)
            loss = loss + smooth_weight * _normalized_smooth_loss(person_info.smpl_local_poses, init, max_pose)
            loss = loss + acceleration_weight * _normalized_acceleration_loss(person_info.smpl_local_poses, init, max_pose)
    return loss


def _clamp_human_smpl_refinement(people_infos, dataset) -> None:
    max_translation = float(getattr(dataset, "human_smpl_max_translation_delta", 0.04))
    max_pose = float(getattr(dataset, "human_smpl_max_pose_delta", 0.08))

    for person_info in people_infos:
        if "init_smpl_translation" not in person_info.misc:
            continue
        translation_controls = person_info.misc.get("smpl_translation_controls")
        if translation_controls is not None:
            delta = translation_controls.data
            norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = (max_translation / norm).clamp(max=1.0)
            translation_controls.data.copy_(delta * scale)
        pose_controls = person_info.misc.get("smpl_pose_controls")
        if pose_controls is not None:
            pose_controls.data.clamp_(min=-max_pose, max=max_pose)


def densify_prune_background(scene_gaussians, opt, scene_extent, visibility_filter, radii, viewspace_point_tensor, iteration):
    """Run conservative 3DGS densification for the static background model."""
    n_points = scene_gaussians.get_n_points
    if n_points == 0:
        return

    if visibility_filter.shape[0] != n_points:
        if visibility_filter.shape[0] > n_points:
            visibility_filter = visibility_filter[-n_points:]
            radii = radii[-n_points:]
        else:
            print(
                f"[WARNING] Skipping background densification: visibility has "
                f"{visibility_filter.shape[0]} entries for {n_points} Gaussians"
            )
            return

    bg_viewspace_points = _background_viewspace_points(viewspace_point_tensor)
    if bg_viewspace_points is None or bg_viewspace_points.shape[0] != n_points:
        n_viewspace = 0 if bg_viewspace_points is None else bg_viewspace_points.shape[0]
        print(
            f"[WARNING] Skipping background densification: viewspace tensor has "
            f"{n_viewspace} entries for {n_points} Gaussians"
        )
        return

    scene_gaussians.max_radii2D[visibility_filter] = torch.max(
        scene_gaussians.max_radii2D[visibility_filter],
        radii[visibility_filter],
    )
    scene_gaussians.add_densification_stats(bg_viewspace_points, visibility_filter)

    if iteration == opt.densification_interval:
        print("[background] Densification parameters:")
        print(f"  densify_from_iter: {opt.densify_from_iter}")
        print(f"  densify_until_iter: {opt.densify_until_iter}")
        print(f"  densification_interval: {opt.densification_interval}")
        print(f"  densify_grad_threshold: {opt.densify_grad_threshold}")

    if (
        iteration > opt.densify_from_iter
        and iteration % opt.densification_interval == 0
        and iteration < opt.densify_until_iter
    ):
        max_background_gaussians = _background_gaussian_cap(scene_gaussians, opt)
        if max_background_gaussians is not None and n_points >= max_background_gaussians:
            print(
                f"[background] Skipping densification at iter {iteration}: "
                f"{n_points} Gaussians already reached cap {max_background_gaussians}"
            )
        else:
            before = scene_gaussians.get_n_points
            densify_threshold = _adaptive_background_densify_threshold(scene_gaussians, opt)
            scene_gaussians.densify_and_prune(
                densify_threshold,
                min_opacity=0.005,
                extent=scene_extent,
                max_screen_size=20,
                delete_large=True,
                iter=iteration,
            )
            pruned_to_cap = 0
            if max_background_gaussians is not None:
                pruned_to_cap = _prune_background_to_cap(scene_gaussians, max_background_gaussians)
            after = scene_gaussians.get_n_points
            print(
                f"[background] Densified/pruned at iter {iteration}: {before} -> {after} "
                f"Gaussians (threshold={densify_threshold:.6g}, cap_pruned={pruned_to_cap})"
            )

    if iteration % opt.opacity_reset_interval == 0 and iteration < opt.densify_until_iter:
        scene_gaussians.reset_opacity()

###########################################################################################
##                                   Training function                                   ##
###########################################################################################
def training(
    dataset,
    opt,
    pipe,
    save_iterations,
    test_iterations,
    debug_from,
    exp_name,
    phase: str = "human",
    background_checkpoint: str = None,
    mask_dilation: int = 21,
    human_dir: str = "humans",
    ):
    """
    Train StudioRecon model with background and human phases.

    Args:
        phase: ``background`` trains static scene Gaussians from GEN3C views;
            ``human`` trains dynamic human Gaussians from raw videos.
        background_checkpoint: Background checkpoint used by the human phase.
    """
    first_iter = 0

    if phase not in {"background", "human"}:
        raise ValueError(f"Unsupported StudioRecon training phase: {phase}")
    is_background_phase = phase == "background"
    is_human_phase = phase == "human"
    data_phase = 1 if is_background_phase else 2

    print("="*80)
    print(f"Training phase: {phase}")
    if is_background_phase:
        print("  - Data: GEN3C views plus real input views at timestep 0")
        print("  - Rendering: background only")
        print("  - Loss mask: inverse human mask (background regions)")
        print("  - Optimizing: background Gaussians with densification")
        print("  - Output: optimized background checkpoint for the human phase")
    elif is_human_phase:
        print("  - Data: raw videos at all timesteps")
        print("  - Rendering: humans with frozen background")
        print("  - Deformation: enabled for temporal modeling")
        print("  - Optimizing: human Gaussians + deformation network")
        if background_checkpoint:
            print(f"  - Initialize from: {background_checkpoint}")
    print("="*80)

    # Human train settings
    human_train_opt = HumanOptimizationParams()
    # Preserve the validated human densification warm-up for the release flow.
    human_train_opt.densify_from_iter = 500
    human_train_opt.densify_until_iter = dataset.iter_densify_smpl_until
    human_train_opt.opacity_reset_interval = dataset.person_smpl_reset
    human_train_opt.view_dir_reg = dataset.smpl_view_dir_reg
    human_train_opt.sh_degree = dataset.human_sh_degree

    # SMPL clipping settings
    human_train_opt.clip_init_smpl_opacity = dataset.clip_init_smpl_opacity
    human_train_opt.smpl_opacity_clip_min = dataset.smpl_opacity_clip_min

    if human_train_opt.view_dir_reg:
        print("[INFO] view-direction regularizer is ON")

    # Load train datasets: GEN3C for the background phase, raw videos for the human phase.
    # iteration=None initializes the scene from scratch; checkpoint loading is explicit.
    load_iter = None
    scene, scene_gaussians, people_infos = \
        load_composite_data(
            dataset=dataset,
            pipe=pipe,
            type="train",
            iteration=load_iter,
            exp_name=exp_name,
            human_train_opt=human_train_opt,
            data_phase=data_phase,
            background_checkpoint=background_checkpoint,
            human_dir=human_dir,
        )

    # Compute total generated views for GT-proximity weighting; duplicated GT
    # supervision entries should not change the GEN3C ring size.
    train_camera_names = [cam.fname for cam in scene.getTrainCameras()]
    if is_background_phase:
        n_total_gen3c_views = len({name for name in train_camera_names if name.startswith("gen3c_")})
        gt_entry_count = sum(1 for name in train_camera_names if name.startswith("gt_"))
        gt_unique_count = len({name for name in train_camera_names if name.startswith("gt_")})
        print(
            f"[background] Training views: {n_total_gen3c_views} GEN3C entries, "
            f"{gt_entry_count} GT entries ({gt_unique_count} unique)"
        )
    else:
        n_total_gen3c_views = 481

    # Setup optimizers based on phase.
    if is_background_phase:
        print("[background] Setting up background Gaussian optimizer")
        scene_gaussians.background_initial_points = scene_gaussians.get_n_points
        scene_gaussians.training_setup(opt)
        print(f"[background] Background Gaussians: {scene_gaussians.get_n_points} points")
        print(
            f"[background] Densification cap: {_background_gaussian_cap(scene_gaussians, opt)} "
            f"Gaussians; top-gradient fraction: {getattr(opt, 'background_densify_fraction', 0.2)}"
        )
        # Human optimizers are not called during background training.

    elif is_human_phase:
        if background_checkpoint:
            background_ckpt_path = Path(background_checkpoint)
            if background_ckpt_path.exists():
                print(f"[human] Loading frozen background: {background_ckpt_path}")
                checkpoint = torch.load(background_ckpt_path)
                scene_gaussians.restore(checkpoint['scene_gaussians'], opt)
                print("[human] Background frozen; optimizing humans with deformation")
            else:
                print(f"[human WARNING] Background checkpoint not found: {background_ckpt_path}")
                print("[human] Starting from scratch is not recommended")
        else:
            print("[human WARNING] No background checkpoint provided")

    enable_human_smpl_refinement = _setup_human_smpl_refinement(
        people_infos=people_infos,
        dataset=dataset,
        opt=opt,
        is_human_phase=is_human_phase,
    )
    if enable_human_smpl_refinement:
        people_infos = _materialize_low_frequency_smpl(people_infos, dataset)

    # Load GEN3C human masks for background training.
    # Pre-load and resize masks once to match GEN3C image dimensions
    gen3c_mask_dict = {}
    if is_background_phase:
        gen3c_mask_path = Path(dataset.source_path) / "composite" / "gen3c_output" / "masks"
        if gen3c_mask_path.exists():
            print(f"[background] Loading GEN3C human masks: {gen3c_mask_path}")

            # Get target dimensions from first GEN3C camera
            train_cams = scene.getTrainCameras()
            if len(train_cams) > 0:
                target_height = train_cams[0].image_height
                target_width = train_cams[0].image_width
                print(f"[background] Target mask size: {target_height}x{target_width}")
            else:
                raise RuntimeError("No training cameras found!")

            # Load and resize all masks once
            for mask_file in sorted(list(gen3c_mask_path.glob("*.png")) + list(gen3c_mask_path.glob("*.jpg"))):
                fname = mask_file.stem  # e.g., "gen3c_0000"
                mask_raw = cv2.imread(str(mask_file), 0)
                # Resize to match GEN3C image dimensions
                mask_resized = cv2.resize(mask_raw, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
                # Convert to binary tensor and cache
                mask_tensor = torch.from_numpy(mask_resized > 127).float().cuda()
                gen3c_mask_dict[fname] = mask_tensor

            print(f"[background] Loaded {len(gen3c_mask_dict)} human masks")

            # Also load human masks for GT input views (t=0 frames with gt_ prefix).
            gt_human_mask_path = Path(dataset.source_path) / "composite" / "human_masks"
            if gt_human_mask_path.exists():
                gt_mask_count = 0
                for mask_file in sorted(gt_human_mask_path.glob("view_*_00000.png")):
                    orig_fname = mask_file.stem  # e.g., "view_0_00000"
                    gt_fname = f"gt_{orig_fname}"
                    mask_raw = cv2.imread(str(mask_file), 0)
                    mask_resized = cv2.resize(mask_raw, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
                    mask_tensor = torch.from_numpy(mask_resized > 127).float().cuda()
                    gen3c_mask_dict[gt_fname] = mask_tensor
                    gt_mask_count += 1
                if gt_mask_count > 0:
                    print(f"[background] Added {gt_mask_count} GT input view masks")
        else:
            print(f"[WARNING] GEN3C masks not found at {gen3c_mask_path}")
            print("  Run: bash /tmp/gen_gen3c_masks.sh")
            print("  Proceeding without masks (not recommended)")

    for people_info in people_infos:
        if people_info.view_dir_reg:
            print(f"{people_info.person_number}: View-direction regularizer ON")
        else:
            print(f"{people_info.person_number}: View-direction regularizer OFF")

    if dataset.use_lpips_loss: # True
        from lpips import LPIPS
        lpips = LPIPS(net='vgg').cuda()

        # turn off grad tracking of lpips param
        nets = lpips
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = False
    
    # add refinement model (DeformModel for temporal deformation)
    if is_human_phase and dataset.use_deform:
        print("[human] Enabling DeformModel for temporal deformation")
        deform = DeformModel()
        deform.train_setting(opt)
    else:
        if is_background_phase:
            print("[background] DeformModel disabled (single timestep)")
        deform = None
    
    # background setup
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    white_bg = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
        
    # setup wandb
    if pipe.use_wandb:
        import wandb
        wandb.init(
            project="StudioRecon_human",
            name=exp_name
        )
        setattr(dataset, '_human_opts', human_train_opt)
        setattr(dataset, '_train_opts', opt)
        wandb.config.update(dataset)
        wandb.config.update(opt)

        parsed_dict = wandb.sdk.wandb_helper.parse_config(human_train_opt)
        renamed_dict = dict()
        for k, v in parsed_dict.items():
            renamed_dict[f"human_opt_{k}"] = v
        wandb.config.update(renamed_dict)
        
        # define our custom x axis metric
        wandb.define_metric("loss/step")
        wandb.define_metric("loss/*", step_metric="loss/step")

        # define time axis for metric
        wandb.define_metric("metric/*", step_metric="loss/step")
        wandb.define_metric("infos/*", step_metric="loss/step")
                
        # Back up SMPL-scale
        log_dict = dict()
        for pi in people_infos:
            log_dict[f"_{pi.person_number}/smpl_scale"] = pi.smpl_scale.item()
        wandb.log(log_dict)

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    # Initialize data structures for tracking

    # ==============================  start training  ==============================
    print("------------------------------------------------------------")
    print("\t[INFO] Start training...")
    print("------------------------------------------------------------")
    for iteration in range(first_iter, opt.iterations + 1):

        iter_start.record()

        # Update learning rates based on phase.
        if is_background_phase:
            # Background phase: only update background learning rate.
            scene_gaussians.update_learning_rate(iteration)
        elif is_human_phase:
            # Human phase: background remains frozen.
            pass

        # update learning rate for each person
        for person_info in people_infos:
            person_info.gaussians.update_learning_rate(iteration)

            if person_info.do_trans_grid:
                person_info.grid_optimizer.zero_grad()

        if enable_human_smpl_refinement:
            _zero_low_frequency_smpl_optimizers(people_infos)
            people_infos = _materialize_low_frequency_smpl(people_infos, dataset)

        # enlarge SH degree for each person
        for person_info in people_infos:
            if (person_info.misc['optimized_step'] % dataset.human_sh_degree_enlarge_interval == 0) and (person_info.misc['optimized_step'] > 0):
                person_info.gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()

        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        fname = viewpoint_cam.fname 

        if (iteration - 1) == debug_from:
            pipe.debug = True
            torch.autograd.set_detect_anomaly(True)
        
        # random background
        # Force random background in the human phase to prevent static-background overfitting.
        if dataset.random_background or is_human_phase:
            background = torch.rand(3).float().cuda()

        # calculate refinement residuals
        total_frame = len(scene.getTrainCameras().copy())
        if iteration < dataset.start_deform or not dataset.use_deform:
            d_color, d_opacity = 0.0, 0.0
        else:
            d_color, d_opacity = get_residuals(people_infos, deform, fname, total_frame)
        # ==============================  Calculate reconstruction loss  ==============================

        if opt.lambda_rgb_loss > 0:
            # ------------------------- 1. Render based on phase -------------------------
            if is_background_phase:
                # Background phase: render background only.
                # Pass empty people_infos to skip human rendering.
                human_render_pkg = composite_render(viewpoint_cam, scene_gaussians, [], pipe, background, d_color, d_opacity, \
                                                scaling_modifier = 1.0, override_color = None, render_only_people=False, iteration=iteration)
            elif is_human_phase:
                # Human phase: render only humans with random background.
                human_render_pkg = composite_render(viewpoint_cam, scene_gaussians, people_infos, pipe, background, d_color, d_opacity, \
                                                scaling_modifier = 1.0, override_color = None, render_only_people=True, iteration=iteration)

            if human_render_pkg is None:
                print(f"[INFO] No valid render... skipping iteration {iteration}")
                continue
            image, viewspace_point_tensor, visibility_filter, radii = \
                human_render_pkg["render"], human_render_pkg["viewspace_points"], human_render_pkg["visibility_filter"], human_render_pkg["radii"]
            # alpha value
            alpha = human_render_pkg['mask'].squeeze()
        
            # clip saturated points
            if CLIP_HIGH_RENDERED_RGB:
                image[image > 1] /= image[image > 1] 
            
            # get GTs
            gt_image = viewpoint_cam.gt_image.cuda()

            # Initialize loss mask; background phase sets it from human masks.
            loss_mask = None

            # ------------------------- 2. Apply masks based on phase -------------------------
            if is_background_phase:
                # Background phase: apply inverse human mask to keep background regions.
                loss_mask = None  # Will be used to mask loss calculation
                if fname in gen3c_mask_dict:
                    human_mask = gen3c_mask_dict[fname]  # [H, W], 1=human, 0=background
                    # Resize mask to match rendered image dimensions
                    if human_mask.shape != image.shape[1:]:
                        human_mask = torch.nn.functional.interpolate(
                            human_mask[None, None],
                            size=image.shape[1:],
                            mode='nearest'
                        )[0, 0]
                    human_mask = human_mask[None]  # [1, H, W]
                    
                    # Heuristic: Dilate mask to cover potential boundary errors/misalignment
                    # Expands mask by ~10 pixels in all directions (kernel 21)
                    # This ensures background Gaussians near human boundaries are also ignored
                    kernel_size = mask_dilation
                    padding = kernel_size // 2
                    human_mask = torch.nn.functional.max_pool2d(
                        human_mask[None], # [1, 1, H, W]
                        kernel_size=kernel_size,
                        stride=1,
                        padding=padding
                    )[0] # [1, H, W]
                    
                    loss_mask = 1.0 - human_mask  # Inverse: 1 where background, 0 where humans
                    
                    # Apply mask to images immediately to block gradients for ALL losses (L1, SSIM, LPIPS)
                    # This sets human regions to 0, ensuring dLoss/dImage = 0 there.
                    image = image * loss_mask
                    gt_image = gt_image * loss_mask
                    
                    # Debug: Log masking details every 100 iterations
                    if iteration % 100 == 0:
                        print(f"[background] Iter {iteration}, fname={fname}, mask coverage={human_mask.mean().item():.3f}")
                else:
                    print(f"[WARNING] Iter {iteration}: No mask for fname='{fname}' (available: {list(gen3c_mask_dict.keys())[:5]}...), training full image (artifacts expected!)")

            elif is_human_phase:
                # Human phase: keep GT human pixels and fill the rest with the same random background.
                bg_tensor = background.view(3, 1, 1)

                if viewpoint_cam.gt_mask is not None:
                    gt_mask = viewpoint_cam.gt_mask.cuda()
                    # Resize if needed
                    if gt_mask.shape[1:] != image.shape[1:]:
                        gt_mask = torch.nn.functional.interpolate(
                            gt_mask[None], size=image.shape[1:], mode='nearest'
                        )[0]
                    gt_mask = (gt_mask.max(dim=0, keepdim=True)[0] > 0.5).float()

                    gt_image = gt_image * gt_mask + bg_tensor * (1.0 - gt_mask)
                else:
                    # No human mask available, fill everything with random background
                    gt_image = bg_tensor.expand_as(gt_image)

            # ------------------------- 3. Calculate Losses -------------------------
            # Apply loss masking for background training if loss_mask is set
            
            # Calculate L1 loss
            if loss_mask is not None:
                # Background phase: masked loss only on non-human regions.
                Ll1 = (torch.abs(image - gt_image) * loss_mask).sum() / (loss_mask.sum() + 1e-8)
            else:
                # Human phase or no masking: full loss.
                Ll1 = l1_loss(image, gt_image)
            
            # Calculate D-SSIM loss
            if loss_mask is not None:
                # SSIM with masking is complex, use simple approach: multiply result by mask coverage
                dssim_loss = (1.0 - ssim(image, gt_image)) * loss_mask.mean()
            else:
                dssim_loss = (1.0 - ssim(image, gt_image))
            
            # Calculate LPIPS loss
            if dataset.use_lpips_loss:
                if loss_mask is not None:
                    # LPIPS doesn't support masking well, weight by mask coverage
                    lpips_loss = lpips(image[None], gt_image[None]).mean() * loss_mask.mean()
                else:
                    lpips_loss = lpips(image[None], gt_image[None]).mean()
            else:
                lpips_loss = 0
                
            # Debug: Verify loss masking is working
            if iteration % 100 == 0 and loss_mask is not None:
                print(f"[Loss Masking] Iter {iteration}: mask_mean={loss_mask.mean().item():.3f}, L1_masked={Ll1.item():.4f}")
                
            # (Optional) if optimized with NR grid
            grid_trans_reg_loss = 0
            if person_info.do_trans_grid:
                for person_info in people_infos:
                    if fname not in person_info.fnames:
                        continue
                    grid_trans_reg_loss += (person_info.smpl_deformer.last_trans[-1] ** 2).mean()
                    grid_trans_reg_loss = grid_trans_reg_loss
                     
            # (Optional) if truned on caluclate density regularization loss
            density_reg = 0
            if dataset.use_density_reg_loss:
                # Apply density reg to FULL image (no masking)
                # This penalizes high density everywhere, including human Gaussians in background.
                # Helps keep Gaussians clean and tight
                density_reg = denisty_reg_loss(alpha)

            # (Optional) Temporal Pose Regularization (Smoothness)
            pose_reg_loss = 0
            if opt.lambda_pose_reg > 0:
                # Calculate velocity of SMPL parameters: ||param[t] - param[t-1]||^2
                # We can access all frames via person_info.smpl_local_poses (N_frames, 23, 3)
                # and person_info.smpl_global_poses (N_frames, 3)
                
                for person_info in people_infos:
                    # Local Pose (Body)
                    # [T, 23, 3] -> [T-1, 23, 3]
                    local_pose = person_info.smpl_local_poses
                    if local_pose.shape[0] > 1:
                        local_velocity = local_pose[1:] - local_pose[:-1]
                        pose_reg_loss += (local_velocity ** 2).mean()
                    
                    # Global Pose (Root Orientation)
                    # [T, 3] -> [T-1, 3]
                    global_pose = person_info.smpl_global_poses
                    if global_pose.shape[0] > 1:
                        global_velocity = global_pose[1:] - global_pose[:-1]
                        pose_reg_loss += (global_velocity ** 2).mean()

            smpl_refinement_loss = _human_smpl_refinement_loss(people_infos, dataset, opt, iteration) if enable_human_smpl_refinement else torch.tensor(0.0, device=image.device)
                
            # (Optional) Calculate mask loss
            # Only for the human phase with raw video masks.
            mask_loss = 0
            if dataset.use_mask_loss and is_human_phase:
                # Mask loss only for the human phase.
                if viewpoint_cam.gt_mask is not None:
                    # Extract ground truth mask (1=human, 0=background).
                    gt_mask = viewpoint_cam.gt_mask.cuda()[:3, :, :]
                    gt_mask = gt_mask.max(dim=0, keepdim=False)[0]  # [H, W]
                    gt_mask = (gt_mask > 0.5).float()
                    mask_loss = l1_loss(alpha.squeeze(), gt_mask.squeeze())
            
            # total loss
            loss = (1.0 - opt.lambda_dssim) * Ll1 \
                    + opt.lambda_dssim * dssim_loss \
                    + opt.lambda_mask * mask_loss \
                    + opt.lambda_trans_reg * grid_trans_reg_loss \
                    + opt.lambda_lpips * lpips_loss \
                    + opt.lambda_pose_reg * pose_reg_loss  # SMPL temporal smoothness
                    
            # get image_loss scaler
            lambda_rgb = opt.lambda_rgb_loss
            loss = loss * lambda_rgb
            loss = loss + opt.lambda_density_reg * density_reg
            loss = loss + smpl_refinement_loss

            # regularize gaussians drifting to zero opacity
            if deform is not None and iteration >= dataset.start_deform and dataset.use_deform:
                loss += opt.lambda_opacity_reg * lambda_rgb * torch.mean(torch.relu(-d_opacity))
                loss += opt.lambda_color_reg * lambda_rgb * torch.mean(torch.abs(d_color))

            # Apply GT view boosting in the background phase.
            if is_background_phase:
                view_weight = compute_gen3c_view_weight(fname, gt_boost=2.0, n_total_views=n_total_gen3c_views)
                loss = loss * view_weight

            # ------------------------- 4. Logging -------------------------
            log_dict = dict()
            if pipe.use_wandb:
                log_dict = {
                    "loss/step": iteration,
                    "loss/dssim_loss": lambda_rgb * opt.lambda_dssim * dssim_loss.detach(),
                    "loss/rgb_loss": lambda_rgb * (1.0 - opt.lambda_dssim) * Ll1.detach(),
                    "loss/lpips_loss": lambda_rgb * opt.lambda_lpips * (lpips_loss.detach() if isinstance(lpips_loss, torch.Tensor) else float(lpips_loss)),
                    "loss/mask_loss": lambda_rgb * opt.lambda_mask * (mask_loss.detach() if isinstance(mask_loss, torch.Tensor) else float(mask_loss)),
                    "loss/grid_reg_loss": lambda_rgb * opt.lambda_trans_reg * (grid_trans_reg_loss.detach() if isinstance(grid_trans_reg_loss, torch.Tensor) else float(grid_trans_reg_loss)),
                    "loss/density_reg_loss": lambda_rgb * opt.lambda_density_reg * (density_reg.detach() if isinstance(density_reg, torch.Tensor) else float(density_reg)),
                    "loss/human_smpl_refinement_loss": smpl_refinement_loss.detach(),
                    "infos/d_color": d_color,
                    "infos/d_opacity": d_opacity,
                }
            
        else: # if opt.lambda_rgb_loss is 0, skip loss calculation
            loss = 0
            Ll1 = 0
            if pipe.use_wandb:
                log_dict = {
                    "loss/step": iteration,
                }
        
        # error handling
        if (loss.isnan() + loss.isinf()) > 0:
            print(f"\n{'='*80}")
            print(f"[ERROR] NaN/Inf detected at iteration {iteration}")
            print(f"{'='*80}")
            print(f"Total loss: {loss}")
            print(f"Ll1: {Ll1}")
            print(f"dssim_loss: {dssim_loss}")
            print(f"mask_loss: {mask_loss}")
            print(f"lpips_loss: {lpips_loss}")
            print(f"density_reg: {density_reg}")
            print(f"smpl_refinement_loss: {smpl_refinement_loss}")
            print(f"grid_trans_reg_loss: {grid_trans_reg_loss}")
            print("\nRendered image stats:")
            print(f"  image: min={image.min()}, max={image.max()}, mean={image.mean()}")
            print(f"  gt_image: min={gt_image.min()}, max={gt_image.max()}, mean={gt_image.mean()}")
            print(f"  alpha: min={alpha.min()}, max={alpha.max()}, mean={alpha.mean()}")
            print("\nSMPL parameters:")
            for pi in people_infos:
                print(f"  Human {int(pi.person_number):03}:")
                print(f"    smpl_scale: {pi.smpl_scale.item()}")
                print(f"    smpl_global_poses: min={pi.smpl_global_poses.min()}, max={pi.smpl_global_poses.max()}")
                print(f"    smpl_local_poses: min={pi.smpl_local_poses.min()}, max={pi.smpl_local_poses.max()}")
                print(f"    n_gaussians: {pi.gaussians.get_n_points}")
                print(f"    opacity: min={pi.gaussians.get_opacity.min()}, max={pi.gaussians.get_opacity.max()}, mean={pi.gaussians.get_opacity.mean()}")
            print(f"{'='*80}\n")
            for k, v in log_dict.items():
                print(f"log_dict: {k} | {v}")
            raise ValueError("Loss is NaN - see debug output above")
            
        # =========================  update gaussians w/ reconstruction loss  =========================
        
        if loss > 0:
            loss.backward()
            # Densify/prune humans during the human phase.
            if is_human_phase:
                if iteration > dataset.iter_smpl_densify and (iteration < dataset.iter_densify_smpl_until):
                    with torch.no_grad():
                        densify_prune_people_infos(
                                                fname=fname,
                                                people_infos=people_infos,
                                                opt=human_train_opt,
                                                scene_extent=scene.cameras_extent,
                                                d_opacity=d_opacity,
                                                visibility_filter=visibility_filter,
                                                radii=radii,
                                                viewspace_point_tensor=viewspace_point_tensor,
                                                scene=scene,
                                                scene_gaussians=scene_gaussians,
                                                pipe=pipe,
                                                )
                # Prune human Gaussians after densification.
                elif iteration > dataset.iter_smpl_densify and (iteration < dataset.iter_prune_smpl_until):
                    with torch.no_grad():
                        prune_points_people_infos(
                                                fname=fname,
                                                people_infos=people_infos,
                                                opt=human_train_opt,
                                                scene_extent=scene.cameras_extent,
                                                d_opacity=d_opacity,
                                                )
            elif is_background_phase and iteration < opt.densify_until_iter:
                with torch.no_grad():
                    densify_prune_background(
                        scene_gaussians=scene_gaussians,
                        opt=opt,
                        scene_extent=scene.cameras_extent,
                        visibility_filter=visibility_filter,
                        radii=radii,
                        viewspace_point_tensor=viewspace_point_tensor,
                        iteration=iteration,
                    )
            
            # update refine network from recon loss
            if deform is not None:
                torch.nn.utils.clip_grad_norm_(deform.deform.parameters(), max_norm=1.0)
                deform.optimizer.step()
                deform.optimizer.zero_grad()
                deform.update_learning_rate(iteration)

            # ------------------------- 4. Optimizer steps based on phase -------------------------
            if is_background_phase:
                # Background phase: only update background.
                scene_gaussians.optimizer.step()
                scene_gaussians.optimizer.zero_grad(set_to_none = True)
                # Do not update humans; they are not rendered.

            elif is_human_phase:
                # Human phase: only update humans and deformation; background is frozen.
                # DO NOT step background optimizer
                for person_info in people_infos:
                    # Human phase: no bbox check needed; mask handles visibility.
                    # If human not visible, mask=0 -> loss=0 -> no gradients
                    # Always update optimizers (they'll get zero gradients if no human visible)

                    # update gaussian parameters
                    # Freeze opacity early so silhouette/pose gradients affect geometry first.
                    if iteration < opt.freeze_opacity_until_iter:
                        person_info.gaussians._opacity.grad = None

                    person_info.gaussians.optimizer.step()
                    person_info.gaussians.optimizer.zero_grad(set_to_none = True)
                    person_info.misc['optimized_step'] += 1

                    if person_info.do_trans_grid:
                        person_info.grid_optimizer.step()
                        person_info.grid_optimizer.zero_grad()
                        person_info.smpl_deformer.last_trans = []

                    smpl_step_active = _human_smpl_refinement_active(dataset, iteration)
                    if enable_human_smpl_refinement:
                        _step_low_frequency_smpl_optimizers([person_info], dataset, smpl_step_active)

            if enable_human_smpl_refinement:
                people_infos = _materialize_low_frequency_smpl(people_infos, dataset, detach=True)

            loss = loss.detach()    

        # get new residuals after densify or prune
        # Background phase has no deformation; human phase uses DeformModel after start_deform.
        if is_background_phase or iteration < dataset.start_deform or not dataset.use_deform or deform is None:
            d_color, d_opacity = 0.0, 0.0
        else:
            d_color, d_opacity = get_residuals(people_infos, deform, fname, total_frame)

        # append total loss
        log_dict["loss/tot_loss"] = loss.detach() if isinstance(loss, torch.Tensor) else loss

        # ==============================  log  ==============================
        
        iter_end.record()
        
        # ==============================  save files  ==============================
        
        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * (loss.item() if isinstance(loss, torch.Tensor) else loss) + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                n_background = scene_gaussians.get_n_points
                n_human = sum(pi.gaussians.get_n_points for pi in people_infos)
                progress_bar.set_postfix(
                    {
                        "Loss": f"{ema_loss_for_log:.{7}f}",
                        "N_human": n_human,
                        "N_bg": n_background,
                    }
                )
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            if (iteration in save_iterations):
                print(f"[INFO] Saving data at iteration {iteration}")
                save_path = Path(scene.model_path) / f"iteration_{iteration}"
                save_path.mkdir(parents=True, exist_ok=True)

                # save background point cloud
                scene.gaussians.save_ply(save_path / "background_pcd.ply")

                for person_info in people_infos:
                    # save human point cloud
                    person_info.gaussians.save_ply(save_path / f"human_{int(person_info.person_number):03}.ply")

                    # save SMPL parameters
                    smpl_params_tensor = torch.cat([
                        person_info.smpl_scale.reshape(1,1).repeat(len(person_info.smpl_global_poses), 1),
                        person_info.smpl_global_poses,
                        person_info.smpl_local_poses
                    ], dim=-1)
                    smpl_params = smpl_params_tensor.detach().cpu()
                    pandas.to_pickle(smpl_params, save_path / f"smpl_params_{int(person_info.person_number):03}.pkl")

                if deform is not None:
                    deform.save_weights(save_path)

                # Save checkpoint for phase transitions
                checkpoint = {
                    'scene_gaussians': (
                        scene_gaussians.active_sh_degree,
                        scene_gaussians._xyz,
                        scene_gaussians._features_dc,
                        scene_gaussians._features_rest,
                        scene_gaussians._scaling,
                        scene_gaussians._rotation,
                        scene_gaussians._opacity,
                        scene_gaussians.max_radii2D,
                        scene_gaussians.xyz_gradient_accum,
                        scene_gaussians.denom,
                        scene_gaussians.optimizer.state_dict(),
                        scene_gaussians.spatial_lr_scale,
                    ),
                    'iteration': iteration,
                    'phase': phase,
                }
                torch.save(checkpoint, save_path / "checkpoint.pth")
                print(f"[INFO] Checkpoint saved: {save_path / 'checkpoint.pth'}")

            # Do rendering
            if (iteration in test_iterations):
                print(f"[INFO] Rendering results at iteration {iteration}")
                os.makedirs(scene.model_path + "/training", exist_ok=True)
                render_full_video(Path(scene.model_path)/ "training", scene, people_infos,
                                  pipe, background, deform, dataset.start_deform, deform is not None, iteration, type="gt", render_only_people=False)
                render_full_video(Path(scene.model_path)/ "training", scene, people_infos,
                                  pipe, background, deform, dataset.start_deform, deform is not None, iteration, type=pipe.render_type) # circle / wave / fix
                render_full_canonical(Path(scene.model_path) / "training", people_infos, pipe, white_bg, d_color, d_opacity, iteration)

            if iteration % pipe.log_interval == 0:
                image_log_path = Path(scene.model_path)/ "training" / "log_images"
                image_log_path.mkdir(parents=True, exist_ok=True)
                render_log_images(image_log_path, viewpoint_cam, scene_gaussians, people_infos, pipe, background, d_color, d_opacity, iteration)

                canonical_log_path = Path(scene.model_path)/ "training" / "log_canonical"
                canonical_log_path.mkdir(parents=True, exist_ok=True)
                render_canonical_images(canonical_log_path, people_infos, pipe, white_bg, d_color, d_opacity, iteration)

                if deform is not None:
                    deform_image_path = Path(scene.model_path)/ "training" / "deform_images"
                    deform_image_path.mkdir(parents=True, exist_ok=True)
                    render_deform_images(deform_image_path, viewpoint_cam, scene_gaussians, people_infos, pipe, background, d_color, d_opacity, iteration)

        # ==============================  additional operations  ==============================
        
        with torch.no_grad():
            # Clip SHs
            if dataset.iter_clip_person_shs > 0:
                if iteration % dataset.iter_clip_person_shs:
                    for person_info in people_infos:
                        n_clipped = person_info.gaussians.clip_invalid_shs()
                        if pipe.use_wandb:
                            pnum = person_info.person_number
                            log_dict[f"_{pnum}/n_clipped"] = n_clipped

            # fix SMPL initial vertices
            if iteration < dataset.iter_fix_smpl_init_verts:
                for person_info in people_infos:
                    person_info.gaussians.fix_smpl_init_position()       # reset gaussians to have initial points
        
        # ==============================  logging  ==============================
        # Append additional informations in logger
        if pipe.use_wandb:
            for pi in people_infos:
                pnum = int(pi.person_number)
                p_n_gaussian = pi.gaussians.get_n_points
                person_iteration = pi.misc['optimized_step']
                log_dict[f"_{pnum}/n_gaussian"] = p_n_gaussian
                log_dict[f"_{pnum}/step"] = person_iteration
                
                lbs_grid_offset = None
                lbs_grid_scale = None
                if hasattr(pi.smpl_deformer , "lbs_voxel_final"):
                    lbs_grid_offset = pi.smpl_deformer.offset.clone().reshape(1, -1)
                    lbs_grid_scale = pi.smpl_deformer.scale.clone().reshape(1, -1)
                n_nan = pi.gaussians.prune_infnan_points(offset=lbs_grid_offset, scale=lbs_grid_scale)
                
                if n_nan > 0:
                    if f"_{pnum}/n_nan" not in log_dict:
                        log_dict[f"_{pnum}/n_nan"] = n_nan
                    else:
                        log_dict[f"_{pnum}/n_nan"] += n_nan

                valid_idx = pi.gaussians.denom > 0
                if (valid_idx.sum() > 0) and iteration % 10 == 0:
                    grads = torch.norm(pi.gaussians.xyz_gradient_accum[valid_idx] / pi.gaussians.denom[valid_idx], dim=-1).squeeze()
                    log_dict[f"_{pnum}/grads_max"] = grads.max()
                    log_dict[f"_{pnum}/grads_min"] = grads.min()
                    log_dict[f"_{pnum}/grads_min"] = grads.std()
                    log_dict[f"_{pnum}/n_valid"] = (valid_idx.sum())
                    log_dict[f"_{pnum}/valid_ratio"] = (valid_idx.sum()) / p_n_gaussian
                    log_dict[f"_{pnum}/over_thrs"] = (grads >= human_train_opt.densify_grad_threshold).sum()
                    
        # Do logging
        if pipe.use_wandb:
            wandb.log(log_dict)

###########################################################################################
##                             Person densification functions                            ##
###########################################################################################

def densify_prune_people_infos(fname, people_infos: List, opt, scene_extent, d_opacity, visibility_filter, radii, viewspace_point_tensor, scene, scene_gaussians, pipe):
    gaussian_n_offset = 0
    for p_id, person_info in enumerate(people_infos):
        # No bbox check needed; masks handle visibility in both phases.
        _gaussians = person_info.gaussians
        person_visibility_filter = visibility_filter[gaussian_n_offset:gaussian_n_offset+_gaussians.get_n_points]
        person_radii = radii[gaussian_n_offset:gaussian_n_offset+_gaussians.get_n_points]
        person_viewspace_point_tensor_grad = viewspace_point_tensor[p_id].grad          # [_idx:_idx+pi.gaussians.get_n_points]
        _gaussians.max_radii2D[person_visibility_filter] = torch.max(_gaussians.max_radii2D[person_visibility_filter], person_radii[person_visibility_filter])
        _gaussians.add_densification_stats(None, person_visibility_filter, person_viewspace_point_tensor_grad)
        
        person_iteration = person_info.misc['optimized_step']

        if isinstance(d_opacity, torch.Tensor):
            _d_opacity = d_opacity[gaussian_n_offset:gaussian_n_offset+_gaussians.get_n_points]
        else:
            _d_opacity = d_opacity
        
        gaussian_n_offset += person_info.gaussians.get_n_points

        # Debug: Log densification parameters on first densification attempt
        if person_iteration == opt.densification_interval:
            print(f"[DEBUG] Human {person_info.person_number} densification params:")
            print(f"  densify_from_iter: {opt.densify_from_iter}")
            print(f"  densify_until_iter: {opt.densify_until_iter}")
            print(f"  densification_interval: {opt.densification_interval}")

        if person_iteration > opt.densify_from_iter and person_iteration % opt.densification_interval == 0 and person_iteration < opt.densify_until_iter:
            print(f"[DEBUG] Densifying human {person_info.person_number} at iteration {person_iteration}")
            size_threshold = 20
            _gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, 1, size_threshold, \
                d_opacity=_d_opacity, delete_large=True)


def prune_points_people_infos(fname, people_infos, opt, scene_extent, d_opacity):
    gaussian_n_offset = 0
    for person_info in people_infos:
        # No bbox check needed; masks handle visibility in both phases.
        _gaussians = person_info.gaussians

        person_iteration = person_info.misc['optimized_step']
        
        if isinstance(d_opacity, torch.Tensor):
            _d_opacity = d_opacity[gaussian_n_offset:gaussian_n_offset+_gaussians.get_n_points]
        else:
            _d_opacity = d_opacity
        
        gaussian_n_offset += _gaussians.get_n_points
        
        if person_iteration > opt.densify_from_iter and person_iteration % opt.densification_interval == 0: # and person_iteration < opt.densify_until_iter 
            size_threshold = None
            extent = 5 * person_info.smpl_scale.item()
            person_info.gaussians.prune_gaussians(min_opacity=0.005, d_opacity=_d_opacity, \
                extent=extent, max_screen_size=size_threshold, min_scale=None)    

###########################################################################################
##                                    Main function                                      ##
###########################################################################################

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    # basic options
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[10, 3_000, 7_000, 10_000])
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[10, 3_000, 7_000, 10_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--exp_name", type=str, default ="debug")
    # additional options
    parser.add_argument('--bg_radius', type=float, default=10.)
    parser.add_argument("--use_bg_reg", action='store_true')
    parser.add_argument("--reverse_mask", action='store_true')
    parser.add_argument("--use_deform", action='store_true', default=False)
    parser.add_argument("--phase", choices=["background", "human"], default="human",
                        help="Training phase to run.")
    parser.add_argument("--background_checkpoint", type=str, default=None,
                        help="Path to the background checkpoint used by the human phase")
    parser.add_argument("--mask_dilation", type=int, default=21,
                        help="Kernel size for mask dilation (morphological expansion of human masks). Default: 21")
    parser.add_argument("--human_dir", type=str, default="humans",
                        help="Subdirectory name for fitted human outputs under model_path")
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("============================================================")
    print(f"\n[INFO] Optimizing {Path(args.model_path).name}. Experiment name: {args.exp_name}\n")
    print("============================================================")
    
    if args.use_deform:
        print("[INFO] Using refinement network")
    
    lp_extracted = lp.extract(args)
    lp_extracted.bg_radius = args.bg_radius
    lp_extracted.use_bg_reg = args.use_bg_reg
    lp_extracted.reverse_mask = args.reverse_mask
    lp_extracted.use_deform = args.use_deform

    # Initialize system state (RNG)
    safe_state(args.quiet)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp_extracted,
        op.extract(args),
        pp.extract(args),
        args.save_iterations,
        args.test_iterations,
        args.debug_from,
        args.exp_name,
        phase=args.phase,
        background_checkpoint=args.background_checkpoint,
        mask_dilation=args.mask_dilation,
        human_dir=args.human_dir,
    )

    print(f"\n[{args.phase}] Training complete.")
