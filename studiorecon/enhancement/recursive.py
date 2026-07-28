"""Internal DiFiX engine used by StudioRecon enhancement wrappers.

The release-facing final video path is ``studiorecon.enhancement.difix_final``
and ``studiorecon.rendering.render``. This module keeps the broader
DiFiX implementation because GEN3C refinement and final rendered-video
enhancement share the same low-level model code, but users should not need to
call this module directly for the paper pipeline.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, List, Union, Tuple, Dict
from PIL import Image
import numpy as np
import torch
from tqdm import tqdm

# Add vendored DiFiX source to path.
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "third_party" / "Difix3D" / "src"))
sys.path.insert(0, str(_REPO_ROOT / "third_party" / "Difix3D"))

from pipeline_difix import DifixPipeline
from peft import LoraConfig

# Import temporal attention injection module
try:
    from temporal_attention_injection import (
        setup_temporal_attention,
        set_all_modes,
        set_all_flows,
        set_all_image_sizes,
        clear_all_stored,
        reset_all_debug_counters,
        print_debug_summary,
        set_debug,
    )
    ATTENTION_INJECTION_AVAILABLE = True
except ImportError:
    ATTENTION_INJECTION_AVAILABLE = False
    print("Warning: temporal_attention_injection module not found. --attention_injection will not be available.")


def load_video_frames(video_path: str) -> Tuple[List[Image.Image], float]:
    """Load all frames from a video file. Returns frames and FPS."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame_rgb))

    cap.release()
    print(f"Loaded {len(frames)} frames from video (original FPS: {fps:.2f})")
    return frames, fps


def load_frames_from_directory(frames_dir: str, extensions: tuple = ('.png', '.jpg', '.jpeg')) -> List[Image.Image]:
    """Load frames from a directory of images."""
    frames_dir = Path(frames_dir)

    # Get all image files and sort them
    image_files = sorted([
        f for f in frames_dir.iterdir()
        if f.suffix.lower() in extensions
    ])

    frames = [Image.open(f).convert('RGB') for f in tqdm(image_files, desc="Loading frames")]
    print(f"Loaded {len(frames)} frames from directory")
    return frames


def save_frames_as_video(frames: List[Image.Image], output_path: str, fps: int = 30):
    """Save frames as a video file using ffmpeg for H.264 codec compatibility."""
    import subprocess
    import tempfile
    import shutil

    if len(frames) == 0:
        print("No frames to save")
        return

    # Get frame dimensions from first frame
    width, height = frames[0].size

    # Create temporary directory for frames
    temp_dir = tempfile.mkdtemp()

    try:
        # Save frames as PNG
        for i, frame in enumerate(tqdm(frames, desc="Saving frames")):
            frame.save(os.path.join(temp_dir, f"{i:05d}.png"))

        # Use ffmpeg to create H.264 video
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", os.path.join(temp_dir, "%05d.png"),
            "-c:v", "libx264",
            "-crf", "18",
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            output_path,
            "-loglevel", "error"
        ]

        subprocess.run(cmd, check=True)
        print(f"Saved video to {output_path}")
    finally:
        # Clean up temporary directory
        shutil.rmtree(temp_dir)


# =============================================================================
# Latent Space Utilities
# =============================================================================

def encode_to_latent(vae, image: Image.Image, device: str = "cuda") -> torch.Tensor:
    """Encode PIL image to VAE latent space."""
    from torchvision import transforms

    # Preprocess image
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    img_tensor = transform(image).unsqueeze(0).to(device, dtype=vae.dtype)

    with torch.no_grad():
        latent = vae.encode(img_tensor).latent_dist.sample()
        latent = latent * vae.config.scaling_factor

    return latent


def decode_from_latent(vae, latent: torch.Tensor) -> Image.Image:
    """Decode VAE latent to PIL image."""
    with torch.no_grad():
        latent = latent / vae.config.scaling_factor
        image = vae.decode(latent).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
        image = (image * 255).astype(np.uint8)

    return Image.fromarray(image)


def warp_latent_with_flow(latent: torch.Tensor, flow: np.ndarray) -> torch.Tensor:
    """
    Warp latent tensor using optical flow.
    Flow is computed at image resolution, so we need to scale it for latent resolution.

    Args:
        latent: Latent tensor of shape (1, C, H_latent, W_latent)
        flow: Optical flow at image resolution (H_img, W_img, 2)

    Returns:
        Warped latent tensor
    """
    import torch.nn.functional as F

    device = latent.device
    dtype = latent.dtype
    _, C, H_latent, W_latent = latent.shape
    H_img, W_img = flow.shape[:2]

    # Scale flow to latent resolution (typically 8x smaller)
    scale_h = H_latent / H_img
    scale_w = W_latent / W_img

    # Resize flow to latent resolution
    flow_resized = np.stack([
        np.array(Image.fromarray(flow[:, :, 0]).resize((W_latent, H_latent), Image.BILINEAR)) * scale_w,
        np.array(Image.fromarray(flow[:, :, 1]).resize((W_latent, H_latent), Image.BILINEAR)) * scale_h,
    ], axis=-1)

    # Create sampling grid
    grid_y, grid_x = np.mgrid[0:H_latent, 0:W_latent].astype(np.float32)

    # Add flow to get warped coordinates
    warped_x = grid_x + flow_resized[:, :, 0]
    warped_y = grid_y + flow_resized[:, :, 1]

    # Normalize to [-1, 1] for grid_sample
    warped_x = 2.0 * warped_x / (W_latent - 1) - 1.0
    warped_y = 2.0 * warped_y / (H_latent - 1) - 1.0

    # Stack and convert to tensor
    grid = np.stack([warped_x, warped_y], axis=-1)
    grid = torch.from_numpy(grid).unsqueeze(0).to(device, dtype=dtype)

    # Warp using grid_sample
    warped_latent = F.grid_sample(
        latent, grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=True
    )

    return warped_latent


# =============================================================================
# Temporal Consistency Methods
# =============================================================================

def blend_references_temporal(reference_frames: List[Image.Image], window: int = 3) -> List[Image.Image]:
    """
    Blend each reference with its temporal neighbors using Gaussian-like weights.
    This smooths transitions between reference frames before they're used.

    Args:
        reference_frames: List of reference images
        window: Number of frames to blend (should be odd)

    Returns:
        List of blended reference images
    """
    if window <= 1:
        return reference_frames

    # Ensure odd window
    window = window if window % 2 == 1 else window + 1
    half_window = window // 2

    # Create Gaussian-like weights
    weights = np.exp(-0.5 * np.linspace(-2, 2, window) ** 2)
    weights /= weights.sum()

    blended = []
    n_frames = len(reference_frames)

    print(f"Blending references with window={window}, weights={weights.round(3)}")

    for i in tqdm(range(n_frames), desc="Blending references"):
        # Get neighboring frame indices (with boundary handling)
        indices = [max(0, min(n_frames - 1, i + j - half_window)) for j in range(window)]

        # Load and blend
        accumulated = np.zeros_like(np.array(reference_frames[0]), dtype=np.float64)
        for j, idx in enumerate(indices):
            accumulated += weights[j] * np.array(reference_frames[idx]).astype(np.float64)

        blended.append(Image.fromarray(accumulated.astype(np.uint8)))

    return blended


def temporal_gaussian_smooth(frames: List[Image.Image], sigma: float = 1.0) -> List[Image.Image]:
    """
    Apply Gaussian smoothing across the temporal dimension (post-processing).

    Args:
        frames: List of output frames
        sigma: Standard deviation for Gaussian kernel (higher = more smoothing)

    Returns:
        List of temporally smoothed frames
    """
    from scipy.ndimage import gaussian_filter1d

    print(f"Applying temporal Gaussian smoothing with sigma={sigma}")

    # Stack frames: (T, H, W, C)
    stack = np.stack([np.array(f) for f in frames], axis=0).astype(np.float32)

    # Apply Gaussian smoothing along time axis (axis=0)
    smoothed = gaussian_filter1d(stack, sigma=sigma, axis=0)

    # Clip to valid range and convert back
    smoothed = np.clip(smoothed, 0, 255)

    return [Image.fromarray(smoothed[i].astype(np.uint8)) for i in range(len(frames))]


# Global RAFT model cache
_raft_model = None
_raft_transforms = None
_raft_device = None

# Global WAFT model cache
_waft_model = None
_waft_device = None
_waft_config = None


def get_waft_model(device='cuda'):
    """Load WAFT model (cached for efficiency).

    WAFT (Warping-Alone Field Transforms) is SOTA optical flow model (2025).
    Achieves #1 on Spring, Sintel, KITTI benchmarks.
    Reference: https://arxiv.org/abs/2506.21526
    """
    global _waft_model, _waft_device, _waft_config

    if _waft_model is None or _waft_device != device:
        import sys
        import argparse

        # WAFT is optional and not part of the default StudioRecon release path.
        waft_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'third_party', 'WAFT')
        if waft_path not in sys.path:
            sys.path.insert(0, waft_path)

        try:
            from model import fetch_model
            from utils.utils import load_ckpt
            from inference_tools import InferenceWrapper

            # Create config as argparse.Namespace (WAFT expects this format)
            config = argparse.Namespace(
                feature_encoder='twins',
                iterative_module='vits',
                algorithm='waft-a2',
                use_var=True,
                var_min=0,
                var_max=10,
                iters=5,
                image_size=[432, 960],
                scale=0,
            )

            # Find checkpoint
            ckpt_paths = [
                os.path.join(waft_path, 'ckpts', 'twins', 'zero-shot.pth'),
                os.path.join(waft_path, 'ckpts', 'zero-shot.pth'),
                os.path.join(waft_path, 'checkpoints', 'waft_zero_shot.pth'),
                os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints', 'waft_zero_shot.pth'),
            ]

            ckpt_path = None
            for path in ckpt_paths:
                if os.path.exists(path):
                    ckpt_path = path
                    break

            if ckpt_path is None:
                raise FileNotFoundError(
                    f"WAFT checkpoint not found. Please download from:\n"
                    f"  https://drive.google.com/drive/folders/1joBWKGoH2RUdCgcge8Tz2osOHcQUX5m_\n"
                    f"And place at one of:\n"
                    f"  {ckpt_paths[0]}\n"
                    f"  {ckpt_paths[3]}"
                )

            # Load model
            model = fetch_model(config)
            load_ckpt(model, ckpt_path)
            model = model.to(device).eval()

            # Wrap with inference wrapper
            _waft_model = InferenceWrapper(
                model,
                scale=config.scale,
                train_size=config.image_size,
                pad_to_train_size=False,
                tiling=False
            )
            _waft_device = device
            _waft_config = config
            print(f"Loaded WAFT optical flow model (SOTA 2025, checkpoint: {os.path.basename(ckpt_path)})")

        except Exception as e:
            print(f"Warning: WAFT not available ({e})")
            _waft_model = "unavailable"
            _waft_config = None

    return _waft_model, _waft_config


def get_raft_model(device='cuda'):
    """Load RAFT model and transforms (cached for efficiency)."""
    global _raft_model, _raft_transforms, _raft_device

    if _raft_model is None or _raft_device != device:
        try:
            from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
            weights = Raft_Large_Weights.DEFAULT
            _raft_model = raft_large(weights=weights, progress=False)
            _raft_model = _raft_model.to(device).eval()
            _raft_transforms = weights.transforms()  # Official transforms that rescale to [-1, 1]
            _raft_device = device
            print("Loaded RAFT optical flow model (state-of-the-art accuracy)")
        except ImportError as e:
            print(f"Warning: RAFT not available ({e}), falling back to Farneback")
            _raft_model = "farneback"
            _raft_transforms = None

    return _raft_model, _raft_transforms


def compute_optical_flow_raft(prev_frame: np.ndarray, curr_frame: np.ndarray, device='cuda') -> np.ndarray:
    """
    Compute dense optical flow using RAFT (state-of-the-art deep learning method).

    Uses official torchvision RAFT implementation with proper preprocessing.
    Reference: https://pytorch.org/vision/stable/auto_examples/others/plot_optical_flow.html

    Args:
        prev_frame: Previous frame (RGB, uint8, HWC format)
        curr_frame: Current frame (RGB, uint8, HWC format)
        device: Device to run on

    Returns:
        Flow field of shape (H, W, 2) - displacement in pixels
    """
    import torch.nn.functional as F

    model, transforms = get_raft_model(device)

    if model == "farneback":
        return compute_optical_flow_farneback(prev_frame, curr_frame)

    H, W = prev_frame.shape[:2]

    # Convert HWC uint8 numpy to CHW tensor (keep as uint8, transforms will handle conversion)
    # RAFT expects RGB input
    prev_tensor = torch.from_numpy(prev_frame).permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
    curr_tensor = torch.from_numpy(curr_frame).permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)

    # RAFT requires dimensions divisible by 8, pad if necessary
    pad_h = (8 - H % 8) % 8
    pad_w = (8 - W % 8) % 8

    if pad_h > 0 or pad_w > 0:
        # Pad before transforms (replicate padding)
        prev_tensor = F.pad(prev_tensor.float(), (0, pad_w, 0, pad_h), mode='replicate').to(torch.uint8)
        curr_tensor = F.pad(curr_tensor.float(), (0, pad_w, 0, pad_h), mode='replicate').to(torch.uint8)

    # Apply official RAFT transforms (handles normalization to [-1, 1])
    prev_tensor, curr_tensor = transforms(prev_tensor, curr_tensor)
    prev_tensor = prev_tensor.to(device)
    curr_tensor = curr_tensor.to(device)

    with torch.no_grad():
        # RAFT returns list of flow predictions at different iterations
        # Each prediction is (N, 2, H, W) where 2 = (flow_x, flow_y)
        flow_predictions = model(prev_tensor, curr_tensor)
        flow = flow_predictions[-1]  # Take final iteration (most accurate)

    # Convert to numpy: (1, 2, H, W) -> (H, W, 2)
    flow = flow[0].permute(1, 2, 0).cpu().numpy()

    # Remove padding if applied
    if pad_h > 0 or pad_w > 0:
        flow = flow[:H, :W]

    return flow


def compute_optical_flow_waft(prev_frame: np.ndarray, curr_frame: np.ndarray, device='cuda') -> np.ndarray:
    """
    Compute dense optical flow using WAFT (SOTA 2025 method).

    WAFT (Warping-Alone Field Transforms) achieves #1 on Spring, Sintel, KITTI.
    Reference: https://arxiv.org/abs/2506.21526

    Args:
        prev_frame: Previous frame (RGB, uint8, HWC format)
        curr_frame: Current frame (RGB, uint8, HWC format)
        device: Device to run on

    Returns:
        Flow field of shape (H, W, 2) - displacement in pixels
    """
    model, config = get_waft_model(device)

    if model == "unavailable":
        print("WAFT unavailable, falling back to RAFT")
        return compute_optical_flow_raft(prev_frame, curr_frame, device)

    H, W = prev_frame.shape[:2]

    # Convert HWC uint8 numpy to CHW tensor float32
    # WAFT expects RGB input in range [0, 255] as float32
    prev_tensor = torch.from_numpy(prev_frame).float().permute(2, 0, 1).unsqueeze(0).to(device)  # (1, C, H, W)
    curr_tensor = torch.from_numpy(curr_frame).float().permute(2, 0, 1).unsqueeze(0).to(device)  # (1, C, H, W)

    with torch.no_grad():
        # WAFT returns dict with 'flow' key containing list of flow predictions
        output = model.calc_flow(prev_tensor, curr_tensor)
        flow = output['flow'][-1]  # Take final iteration (most accurate)

    # Convert to numpy: (1, 2, H, W) -> (H, W, 2)
    flow = flow[0].permute(1, 2, 0).cpu().numpy()

    return flow


def compute_optical_flow_farneback(prev_frame: np.ndarray, curr_frame: np.ndarray) -> np.ndarray:
    """
    Compute dense optical flow using Farneback method (classical, less accurate).

    Args:
        prev_frame: Previous frame (RGB, uint8)
        curr_frame: Current frame (RGB, uint8)

    Returns:
        Flow field of shape (H, W, 2)
    """
    import cv2

    # Convert to grayscale
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_RGB2GRAY)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_RGB2GRAY)

    # Compute optical flow
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )

    return flow


def compute_optical_flow(prev_frame: np.ndarray, curr_frame: np.ndarray, flow_model: str = 'raft') -> np.ndarray:
    """
    Compute dense optical flow between two frames.

    Args:
        prev_frame: Previous frame (RGB, uint8)
        curr_frame: Current frame (RGB, uint8)
        flow_model: One of 'waft' (SOTA 2025), 'raft' (good), or 'farneback' (fast/classical)

    Returns:
        Flow field of shape (H, W, 2)
    """
    if flow_model == 'waft':
        try:
            return compute_optical_flow_waft(prev_frame, curr_frame)
        except Exception as e:
            print(f"WAFT failed ({e}), falling back to RAFT")
            try:
                return compute_optical_flow_raft(prev_frame, curr_frame)
            except Exception as e2:
                print(f"RAFT also failed ({e2}), falling back to Farneback")
                return compute_optical_flow_farneback(prev_frame, curr_frame)
    elif flow_model == 'raft':
        try:
            return compute_optical_flow_raft(prev_frame, curr_frame)
        except Exception as e:
            print(f"RAFT failed ({e}), falling back to Farneback")
            return compute_optical_flow_farneback(prev_frame, curr_frame)
    else:  # farneback
        return compute_optical_flow_farneback(prev_frame, curr_frame)


def warp_frame_with_flow(frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """
    Warp a frame using optical flow.

    Args:
        frame: Frame to warp (RGB, uint8)
        flow: Optical flow field (H, W, 2)

    Returns:
        Warped frame
    """
    import cv2

    h, w = flow.shape[:2]

    # Create coordinate grid
    flow_map = np.zeros((h, w, 2), dtype=np.float32)
    flow_map[:, :, 0] = np.arange(w)
    flow_map[:, :, 1] = np.arange(h)[:, np.newaxis]

    # Add flow to get new coordinates
    flow_map += flow

    # Remap
    warped = cv2.remap(
        frame,
        flow_map[:, :, 0],
        flow_map[:, :, 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )

    return warped


def compute_flow_confidence(flow: np.ndarray, prev_frame: np.ndarray, curr_frame: np.ndarray) -> np.ndarray:
    """
    Compute confidence mask for optical flow based on forward-backward consistency
    and warping error.

    Args:
        flow: Forward optical flow (H, W, 2)
        prev_frame: Previous frame (RGB)
        curr_frame: Current frame (RGB)

    Returns:
        Confidence mask (H, W) with values 0-1
    """
    import cv2

    # Warp previous frame to current
    warped_prev = warp_frame_with_flow(prev_frame, flow)

    # Compute color difference (warping error)
    diff = np.abs(warped_prev.astype(np.float32) - curr_frame.astype(np.float32))
    color_error = np.mean(diff, axis=2) / 255.0  # Normalize to 0-1

    # Compute flow magnitude for motion detection
    flow_mag = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
    flow_mag_norm = np.clip(flow_mag / 30.0, 0, 1)  # Normalize, cap at 30 pixels

    # Confidence: low where color error is high or motion is very fast
    confidence = 1.0 - np.clip(color_error * 2 + flow_mag_norm * 0.3, 0, 1)

    # Smooth the confidence mask
    confidence = cv2.GaussianBlur(confidence.astype(np.float32), (15, 15), 0)

    return confidence


def compute_motion_adaptive_confidence(
    flow: np.ndarray,
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    static_threshold: float = 1.0,
    motion_threshold: float = 5.0,
    blur_kernel: int = 1,
    dilation_kernel: int = 11,
    # New parameters for enhanced protection
    flow_exclusion_radius: int = 21,
    flow_exclusion_threshold: float = 3.0,
    gradient_exclusion_threshold: float = 2.0,
    weight_power: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Enhanced motion-adaptive confidence with multi-layer protection against ghosting.

    Layers of protection:
    1. Flow magnitude thresholding with steep falloff
    2. Fixed dilation around detected motion
    3. Local max flow exclusion (adapts to motion speed)
    4. Flow gradient exclusion (catches unreliable edge flow)

    Static regions (flow < static_threshold): HIGH confidence -> inject heavily
    Moving regions (flow > motion_threshold): LOW confidence -> minimal injection

    Args:
        flow: Optical flow (H, W, 2)
        prev_frame: Previous frame (RGB, uint8)
        curr_frame: Current frame (RGB, uint8)
        static_threshold: Flow magnitude below this is considered static (pixels).
                          Default: 1.0 (very conservative)
        motion_threshold: Flow magnitude above this is considered moving (pixels).
                          Default: 5.0 (catches moderate motion)
        blur_kernel: Kernel size for smoothing confidence (1 = no blur). Default: 1
        dilation_kernel: Kernel size for dilating motion mask. Default: 11 pixels.
        flow_exclusion_radius: Neighborhood size for local max flow check. Default: 21.
                               If ANY pixel in this neighborhood has high flow, exclude.
        flow_exclusion_threshold: Flow magnitude threshold for neighborhood exclusion.
                                  Default: 3.0 pixels. Lower = more aggressive.
        gradient_exclusion_threshold: Threshold for flow gradient exclusion.
                                      High gradient = unreliable flow = exclude.
                                      Default: 2.0. Set to 0 to disable.
        weight_power: Power for motion factor falloff. Default: 3.0 (steeper than before).
                      Higher = sharper transition, less partial injection.

    Returns:
        Tuple of:
        - combined_confidence: Final per-pixel confidence (H, W), values 0-1
        - motion_factor: Motion-based confidence (H, W), values 0-1
        - warp_confidence: Warping quality confidence (H, W), values 0-1
    """
    import cv2
    from scipy.ndimage import maximum_filter

    # === 1. Motion-based confidence with steep falloff ===
    flow_mag = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)

    # Linear ramp between thresholds
    motion_factor = 1.0 - np.clip(
        (flow_mag - static_threshold) / (motion_threshold - static_threshold + 1e-6),
        0, 1
    )
    # Steep power falloff (default: 3.0, was 2.0)
    # This reduces partial injection in the transition zone
    motion_factor = motion_factor ** weight_power

    # === 2. Fixed dilation around detected motion ===
    if dilation_kernel > 0:
        motion_mask = (motion_factor < 0.95).astype(np.uint8)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (dilation_kernel, dilation_kernel)
        )
        dilated_mask = cv2.dilate(motion_mask, kernel, iterations=1)
        motion_factor = np.where(dilated_mask == 1, 0.0, motion_factor)

    # === 3. Local max flow exclusion (ADAPTIVE to motion speed) ===
    # If ANY nearby pixel has high flow, exclude this pixel too
    # This automatically creates larger exclusion zones for fast motion
    if flow_exclusion_radius > 0 and flow_exclusion_threshold > 0:
        local_max_flow = maximum_filter(flow_mag, size=flow_exclusion_radius)
        flow_exclusion = local_max_flow > flow_exclusion_threshold
        motion_factor = np.where(flow_exclusion, 0.0, motion_factor)

    # === 4. Flow gradient exclusion (catches unreliable edge flow) ===
    # High gradient in flow magnitude = flow estimation is uncertain
    # These are typically at object boundaries where ghosting occurs
    if gradient_exclusion_threshold > 0:
        # Compute gradient of flow magnitude
        flow_grad_y = np.abs(np.gradient(flow_mag, axis=0))
        flow_grad_x = np.abs(np.gradient(flow_mag, axis=1))
        flow_gradient = np.maximum(flow_grad_x, flow_grad_y)

        # Dilate gradient mask slightly to catch nearby pixels too
        gradient_mask = (flow_gradient > gradient_exclusion_threshold).astype(np.uint8)
        gradient_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated_gradient_mask = cv2.dilate(gradient_mask, gradient_kernel, iterations=1)

        motion_factor = np.where(dilated_gradient_mask == 1, 0.0, motion_factor)

    # === 5. Warping quality confidence ===
    warped_prev = warp_frame_with_flow(prev_frame, flow)
    color_diff = np.abs(warped_prev.astype(np.float32) - curr_frame.astype(np.float32))
    color_error = np.mean(color_diff, axis=2) / 255.0

    # Steeper falloff for color errors
    warp_confidence = 1.0 - np.clip(color_error * 3.0, 0, 1)

    # === 6. Combine: need BOTH low motion AND good warp quality ===
    combined_confidence = motion_factor * warp_confidence

    # === 7. Optional smoothing (disabled by default) ===
    if blur_kernel > 1:
        combined_confidence = cv2.GaussianBlur(
            combined_confidence.astype(np.float32),
            (blur_kernel, blur_kernel),
            0
        )

    return combined_confidence, motion_factor, warp_confidence


def compute_static_only_confidence(
    flow: np.ndarray,
    static_threshold: float = 0.3,
    erosion_kernel: int = 15,
) -> np.ndarray:
    """
    Ultra-simple confidence: only inject into definitively static pixels.

    This is the CLEANEST solution to ghosting:
    - Binary mask (no partial injection)
    - Very low threshold (only truly static pixels)
    - ERODE the mask to pull away from motion boundaries

    The key insight: it's better to miss some background pixels than to
    inject into any pixel near motion. Erosion ensures we stay far from
    motion boundaries where flow is unreliable.

    Args:
        flow: Optical flow (H, W, 2)
        static_threshold: Maximum flow magnitude to be considered static.
                          Default: 0.3 pixels (very strict)
        erosion_kernel: Kernel size for eroding static mask.
                        Default: 15 (erode ~7 pixels from boundaries)

    Returns:
        Binary confidence mask (H, W), values 0 or 1
    """
    import cv2

    # Flow magnitude
    flow_mag = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)

    # Binary mask: static pixels only
    static_mask = (flow_mag < static_threshold).astype(np.uint8)

    # ERODE to pull away from any motion boundary
    # This is the opposite of dilation and is MORE conservative
    if erosion_kernel > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (erosion_kernel, erosion_kernel)
        )
        static_mask = cv2.erode(static_mask, kernel, iterations=1)

    return static_mask.astype(np.float32)


def compute_warp_confidence(
    curr_frame: np.ndarray,
    warped_prev: np.ndarray,
    max_error: float = 30.0,
    blur_kernel: int = 11,
    return_debug: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """
    SIMPLE confidence based on warp quality only.

    The idea: If warped previous output matches current input well, inject.
    If they don't match (something moved), don't inject.

    This naturally handles motion because:
    - Static regions: warp matches well -> inject
    - Moving regions: warp doesn't match (pose change, occlusion) -> don't inject

    No need for flow analysis, camera compensation, edge detection, etc.

    Args:
        curr_frame: Current input frame (H, W, 3) uint8
        warped_prev: Warped previous output (H, W, 3) uint8
        max_error: Error value at which confidence becomes 0. Default: 30
        blur_kernel: Gaussian blur kernel size for smoothing. Default: 11
        return_debug: If True, also return debug dict

    Returns:
        Soft confidence map (H, W), values 0.0 to 1.0
    """
    import cv2

    # Compute per-pixel error (max across RGB channels)
    error = np.max(np.abs(
        warped_prev.astype(np.float32) - curr_frame.astype(np.float32)
    ), axis=2)

    # Convert error to confidence: 0 error -> 1.0, max_error+ -> 0.0
    confidence = 1.0 - np.clip(error / max_error, 0, 1)

    # Smooth to avoid sharp transitions
    if blur_kernel > 0:
        confidence = cv2.GaussianBlur(confidence.astype(np.float32), (blur_kernel, blur_kernel), 0)

    # Print stats
    coverage = (confidence > 0.5).sum() / confidence.size * 100
    print(f"  [Warp] Error: min={error.min():.1f}, max={error.max():.1f}, median={np.median(error):.1f}")
    print(f"  [Warp] Confidence: min={confidence.min():.2f}, max={confidence.max():.2f}, mean={confidence.mean():.2f}, >50%: {coverage:.1f}%")

    if return_debug:
        debug_dict = {
            'warp_error': np.clip(error / 50.0 * 255, 0, 255).astype(np.uint8),
            'confidence': (confidence * 255).astype(np.uint8),
        }
        return confidence, debug_dict

    return confidence


def compute_smart_confidence(
    curr_frame: np.ndarray,
    flow: np.ndarray,
    warped_prev_output: np.ndarray,
    flow_threshold: float = 0.5,
    warp_threshold: float = 10.0,
    edge_dilation: int = 25,
    final_erosion: int = 11,
    return_debug: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """
    Smart confidence combining multiple signals to reliably distinguish static vs dynamic.

    The key insight: instead of just detecting motion, we combine multiple signals
    that each catch different failure modes:

    1. Flow magnitude - catches obvious motion (WITH CAMERA MOTION COMPENSATION)
    2. Warp quality - catches warping failures (even if flow looks OK)
    3. Edge avoidance - catches boundary regions where flow is unreliable
    4. Flow gradient - catches motion boundaries specifically

    Only inject if ALL signals agree it's safe.

    Args:
        curr_frame: Current input frame (H, W, 3) uint8
        flow: Optical flow (H, W, 2)
        warped_prev_output: Warped previous output (H, W, 3) uint8
        flow_threshold: Max flow to be considered static. Default: 0.5px (very strict)
        warp_threshold: Max warp error (0-255). Default: 10 (very strict)
        edge_dilation: How far to stay from edges. Default: 25px
        final_erosion: Extra safety margin. Default: 11px
        return_debug: If True, also return debug components dict

    Returns:
        If return_debug=False: Binary confidence mask (H, W), values 0 or 1
        If return_debug=True: (mask, debug_dict) where debug_dict contains component masks
    """
    import cv2

    # 1. Flow magnitude check with CAMERA MOTION COMPENSATION
    # When camera moves, all pixels have global flow. We need to detect LOCAL motion.
    # Subtract median flow (global camera motion) to get local motion.
    global_flow_x = np.median(flow[:, :, 0])
    global_flow_y = np.median(flow[:, :, 1])
    local_flow_x = flow[:, :, 0] - global_flow_x
    local_flow_y = flow[:, :, 1] - global_flow_y
    local_flow_mag = np.sqrt(local_flow_x**2 + local_flow_y**2)

    # Debug: print flow stats
    raw_flow_mag = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
    print(f"  [Smart] Global camera motion: ({global_flow_x:.2f}, {global_flow_y:.2f}) px")
    print(f"  [Smart] Raw flow mag: min={raw_flow_mag.min():.2f}, max={raw_flow_mag.max():.2f}, median={np.median(raw_flow_mag):.2f}")
    print(f"  [Smart] Local flow mag: min={local_flow_mag.min():.2f}, max={local_flow_mag.max():.2f}, median={np.median(local_flow_mag):.2f}")

    low_flow = local_flow_mag < flow_threshold

    # 2. Warp quality check (warped previous must match current)
    warp_error = np.max(np.abs(
        warped_prev_output.astype(np.float32) - curr_frame.astype(np.float32)
    ), axis=2)
    good_warp = warp_error < warp_threshold

    # 3. Image edge detection (object boundaries)
    gray = cv2.cvtColor(curr_frame, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 30, 100)

    # 4. Flow gradient detection (motion boundaries) - use LOCAL flow for camera-invariant detection
    flow_grad_x = np.abs(cv2.Sobel(local_flow_mag.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
    flow_grad_y = np.abs(cv2.Sobel(local_flow_mag.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    flow_grad = np.maximum(flow_grad_x, flow_grad_y)
    flow_edges = (flow_grad > 0.3).astype(np.uint8) * 255

    # Combine all edges
    all_edges = cv2.bitwise_or(edges, flow_edges)

    # Dilate edges - stay far away from any boundary
    if edge_dilation > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_dilation, edge_dilation))
        edge_region = cv2.dilate(all_edges, kernel, iterations=1)
        far_from_edge = edge_region == 0
    else:
        far_from_edge = np.ones_like(low_flow, dtype=bool)

    # Combine ALL conditions with AND
    safe_mask = low_flow & good_warp & far_from_edge

    # Final erosion for extra safety
    if final_erosion > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (final_erosion, final_erosion))
        safe_mask = cv2.erode(safe_mask.astype(np.uint8), kernel, iterations=1)

    # Debug: print coverage stats
    coverage = safe_mask.sum() / safe_mask.size * 100
    print(f"  [Smart] Safe mask coverage: {coverage:.1f}% (low_flow: {low_flow.sum()/low_flow.size*100:.1f}%, good_warp: {good_warp.sum()/good_warp.size*100:.1f}%)")

    if return_debug:
        # Create local flow heatmap (0-10px range for visualization)
        local_flow_viz = np.clip(local_flow_mag / 10.0 * 255, 0, 255).astype(np.uint8)
        # Create warp error heatmap
        warp_error_viz = np.clip(warp_error / 50.0 * 255, 0, 255).astype(np.uint8)

        debug_dict = {
            'local_flow_mag': local_flow_viz,  # Heatmap: black=0px, white=10+px
            'low_flow_mask': (low_flow.astype(np.uint8) * 255),  # White=pass threshold
            'good_warp_mask': (good_warp.astype(np.uint8) * 255),  # White=good warp
            'far_from_edge_mask': (far_from_edge.astype(np.uint8) * 255),  # White=far from edge
            'warp_error': warp_error_viz,  # Heatmap: black=0, white=50+
            'safe_mask_before_erosion': ((low_flow & good_warp & far_from_edge).astype(np.uint8) * 255),
        }
        return safe_mask.astype(np.float32), debug_dict

    return safe_mask.astype(np.float32)


def blend_with_optical_flow(
    current_output: Image.Image,
    previous_output: Image.Image,
    current_input: Image.Image,
    previous_input: Image.Image,
    alpha: float = 0.7,
    motion_adaptive: bool = True
) -> Image.Image:
    """
    Warp previous output using optical flow and blend with current output.
    Optionally uses motion-adaptive blending that reduces blending in
    high-motion or unreliable flow areas.

    Args:
        current_output: Current Difix output
        previous_output: Previous Difix output
        current_input: Current input frame (for flow computation)
        previous_input: Previous input frame (for flow computation)
        alpha: Weight for current output (0-1)
        motion_adaptive: If True, use motion-adaptive blending weights

    Returns:
        Blended output
    """
    curr_np = np.array(current_output)
    prev_np = np.array(previous_output)
    curr_input_np = np.array(current_input)
    prev_input_np = np.array(previous_input)

    # Compute BACKWARD flow (curr -> prev) for proper warping
    flow = compute_optical_flow(curr_input_np, prev_input_np)

    # Warp previous output to align with current
    warped_prev = warp_frame_with_flow(prev_np, flow)

    if motion_adaptive:
        # Compute per-pixel confidence based on flow reliability
        confidence = compute_flow_confidence(flow, prev_input_np, curr_input_np)

        # Adaptive alpha: use more of current frame where flow is unreliable
        # confidence=1 (reliable) -> use full blending (alpha)
        # confidence=0 (unreliable) -> use current frame only (1.0)
        adaptive_alpha = alpha + (1.0 - alpha) * (1.0 - confidence)
        adaptive_alpha = adaptive_alpha[:, :, np.newaxis]  # Add channel dim

        # Blend with adaptive weights
        blended = (adaptive_alpha * curr_np.astype(np.float32) +
                   (1 - adaptive_alpha) * warped_prev.astype(np.float32))
    else:
        # Simple uniform blending
        blended = (alpha * curr_np.astype(np.float32) +
                   (1 - alpha) * warped_prev.astype(np.float32))

    blended = np.clip(blended, 0, 255).astype(np.uint8)

    return Image.fromarray(blended)


def inject_previous_output(
    current_input: Image.Image,
    previous_output: Image.Image,
    previous_input: Image.Image,
    alpha: float = 0.2,
    static_threshold: float = 1.5,
    motion_threshold: float = 6.0,
    dilation_kernel: int = 11,
    return_debug: bool = False,
    static_only_mode: bool = False,
    erosion_kernel: int = 15,
    smart_mode: bool = False,
    smart_flow_threshold: float = 0.5,
    smart_warp_threshold: float = 10.0,
    smart_edge_dilation: int = 25,
) -> Union[Image.Image, Tuple[Image.Image, ...]]:
    """
    Inject warped previous clean output into current input render.

    Uses motion-adaptive blending: static background regions receive heavy injection
    for temporal consistency, while moving regions (humans) receive minimal injection
    to prevent ghosting.

    Two modes available:
    - Default (multi-layer): Uses multiple detection layers with dilation
    - Static-only mode: CLEAN & SIMPLE - binary mask, only inject into pixels with
      near-zero flow, eroded to stay far from motion boundaries

    Args:
        current_input: Current input render frame
        previous_output: Previous frame's clean output (refined)
        previous_input: Previous input render frame (for flow computation)
        alpha: Max weight for warped previous output (0-1). Can be higher now (0.3-0.6)
               since moving regions will automatically get near-zero injection.
        static_threshold: Flow magnitude below this is static (full injection). Default: 1.5
                          In static_only_mode: threshold for binary mask (default 0.3)
        motion_threshold: Flow magnitude above this is moving (no injection). Default: 6.0
                          (Not used in static_only_mode)
        dilation_kernel: Kernel size for dilating motion mask to create safety margin
                         around moving objects. Prevents ghosting at edges. Default: 11
                         (Not used in static_only_mode)
        return_debug: If True, also return debug visualizations
        static_only_mode: If True, use ultra-simple binary confidence (recommended).
                          Only injects into pixels with near-zero flow.
        erosion_kernel: Kernel size for eroding static mask (static_only_mode only).
                        Default: 15. Larger = more conservative = less ghosting.

    Returns:
        If return_debug=False: Blended input with temporal hint injected
        If return_debug=True: (blended_input, warped_prev_output, flow_viz,
                               motion_factor_viz, confidence_viz, alpha_viz)
    """
    curr_input_np = np.array(current_input)
    prev_input_np = np.array(previous_input)
    prev_output_np = np.array(previous_output)

    # Compute BACKWARD flow (curr_input -> prev_input) for proper warping
    # This tells us: for each pixel in curr, where did it come from in prev
    flow = compute_optical_flow(curr_input_np, prev_input_np)

    # Warp previous OUTPUT to align with current INPUT
    warped_prev_output = warp_frame_with_flow(prev_output_np, flow)

    if smart_mode:
        # SMART MODE: Combine flow + warp quality + edge avoidance
        combined_confidence = compute_smart_confidence(
            curr_frame=curr_input_np,
            flow=flow,
            warped_prev_output=warped_prev_output,
            flow_threshold=smart_flow_threshold,
            warp_threshold=smart_warp_threshold,
            edge_dilation=smart_edge_dilation,
            final_erosion=11,
        )
        motion_factor = combined_confidence
        warp_confidence = np.ones_like(combined_confidence)
    elif static_only_mode:
        # CLEAN & SIMPLE: Binary mask, only truly static pixels
        # Use lower static_threshold (0.3) for this mode
        effective_threshold = min(static_threshold, 0.3)
        combined_confidence = compute_static_only_confidence(
            flow=flow,
            static_threshold=effective_threshold,
            erosion_kernel=erosion_kernel,
        )
        motion_factor = combined_confidence  # Same in binary mode
        warp_confidence = np.ones_like(combined_confidence)  # Not used
    else:
        # Multi-layer detection (previous approach)
        combined_confidence, motion_factor, warp_confidence = compute_motion_adaptive_confidence(
            flow=flow,
            prev_frame=prev_input_np,
            curr_frame=curr_input_np,
            static_threshold=static_threshold,
            motion_threshold=motion_threshold,
            blur_kernel=1,  # Disabled by default to preserve sharp edges
            dilation_kernel=dilation_kernel,
        )

    # Per-pixel adaptive alpha
    adaptive_alpha = alpha * combined_confidence
    adaptive_alpha = adaptive_alpha[:, :, np.newaxis]  # Add channel dim

    # Blend: inject warped previous clean output into current input render
    injected = ((1 - adaptive_alpha) * curr_input_np.astype(np.float32) +
                adaptive_alpha * warped_prev_output.astype(np.float32))

    injected = np.clip(injected, 0, 255).astype(np.uint8)

    if return_debug:
        # Create visualizations
        flow_mag = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
        flow_mag_norm = np.clip(flow_mag / 30.0, 0, 1)
        flow_viz = (flow_mag_norm * 255).astype(np.uint8)

        motion_factor_viz = (motion_factor * 255).astype(np.uint8)
        confidence_viz = (combined_confidence * 255).astype(np.uint8)
        alpha_viz = (adaptive_alpha[:, :, 0] / max(alpha, 1e-6) * 255).astype(np.uint8)

        return (
            Image.fromarray(injected),
            Image.fromarray(warped_prev_output),
            Image.fromarray(flow_viz),
            Image.fromarray(motion_factor_viz),   # White=static, Black=moving
            Image.fromarray(confidence_viz),      # Final confidence
            Image.fromarray(alpha_viz),           # Actual alpha used (normalized)
        )

    return Image.fromarray(injected)


def inject_previous_outputs_ema(
    current_input: Image.Image,
    prev_buffer: List[Tuple[Image.Image, Image.Image]],  # [(output, input), ...] most recent first
    alpha: float = 0.2,
    decay: float = 0.5,
    static_threshold: float = 1.5,
    motion_threshold: float = 6.0,
    dilation_kernel: int = 11,
    return_debug: bool = False,
    static_only_mode: bool = False,
    erosion_kernel: int = 15,
    smart_mode: bool = False,
    smart_flow_threshold: float = 0.5,
    smart_warp_threshold: float = 10.0,
    smart_edge_dilation: int = 25,
    simple_mode: bool = False,
    simple_max_error: float = 30.0,
    flow_model: str = 'raft',
) -> Union[Image.Image, Tuple[Image.Image, Image.Image, np.ndarray, np.ndarray, Optional[dict]]]:
    """
    Inject warped previous clean outputs into current input render using EMA-style blending.

    Uses motion-adaptive confidence: static background regions receive heavy injection
    for temporal consistency, while moving regions (humans) receive minimal injection
    to prevent ghosting.

    Weight distribution (EMA-style):
    - Frame t-1: alpha * decay^0 = alpha
    - Frame t-2: alpha * decay^1
    - Frame t-3: alpha * decay^2
    - Each weight is further scaled by per-pixel motion confidence

    Args:
        current_input: Current input render frame
        prev_buffer: List of (output, input) tuples, most recent first.
                     Each entry is (clean_output, input_render) from a previous frame.
        alpha: Max weight for injection (0-1). Can be higher now (0.3-0.6)
               since moving regions will automatically get near-zero injection.
        decay: Decay factor for older frames (0-1). Recommended: 0.5
               Higher decay = older frames contribute more
        static_threshold: Flow magnitude below this is static (full injection). Default: 1.5
        motion_threshold: Flow magnitude above this is moving (no injection). Default: 6.0
        dilation_kernel: Kernel size for dilating motion mask to create safety margin
                         around moving objects. Prevents ghosting at edges. Default: 11
        return_debug: If True, also return debug visualizations

    Returns:
        If return_debug=False: Blended input with temporal hint injected
        If return_debug=True: (blended_input, blended_warped_prev, weight_map, motion_map)
    """
    if len(prev_buffer) == 0:
        if return_debug:
            H, W = np.array(current_input).shape[:2]
            empty = np.zeros((H, W), dtype=np.uint8)
            return current_input, current_input, empty, empty
        return current_input

    curr_input_np = np.array(current_input).astype(np.float32)
    H, W = curr_input_np.shape[:2]

    # Accumulate warped outputs with EMA weights
    accumulated_warped = np.zeros_like(curr_input_np)
    accumulated_weight = np.zeros((H, W, 1), dtype=np.float32)
    accumulated_motion = np.zeros((H, W), dtype=np.float32)  # For debug
    smart_debug = None  # Will be populated in smart_mode with return_debug

    for i, (prev_output, prev_input) in enumerate(prev_buffer):
        prev_output_np = np.array(prev_output)
        prev_input_np = np.array(prev_input)

        # Compute BACKWARD flow (curr -> prev) for proper warping
        flow = compute_optical_flow(curr_input_np.astype(np.uint8), prev_input_np, flow_model=flow_model)

        # Warp previous OUTPUT to align with current INPUT
        warped_prev = warp_frame_with_flow(prev_output_np, flow)

        # Compute motion-adaptive confidence
        # - Static background: high confidence -> inject heavily
        # - Moving humans: low confidence -> minimal injection
        if simple_mode:
            # SIMPLE MODE: Just use warp quality as confidence
            # If warped prev matches current -> inject, if not -> don't inject
            if return_debug and i == 0:
                combined_confidence, smart_debug = compute_warp_confidence(
                    curr_frame=curr_input_np.astype(np.uint8),
                    warped_prev=warped_prev,
                    max_error=simple_max_error,
                    blur_kernel=11,
                    return_debug=True,
                )
            else:
                combined_confidence = compute_warp_confidence(
                    curr_frame=curr_input_np.astype(np.uint8),
                    warped_prev=warped_prev,
                    max_error=simple_max_error,
                    blur_kernel=11,
                )
            motion_factor = combined_confidence
        elif smart_mode:
            # SMART MODE: Combine flow + warp quality + edge avoidance
            if return_debug and i == 0:
                # Get debug info from first (most recent) frame only
                combined_confidence, smart_debug = compute_smart_confidence(
                    curr_frame=curr_input_np.astype(np.uint8),
                    flow=flow,
                    warped_prev_output=warped_prev,
                    flow_threshold=smart_flow_threshold,
                    warp_threshold=smart_warp_threshold,
                    edge_dilation=smart_edge_dilation,
                    final_erosion=11,
                    return_debug=True,
                )
            else:
                combined_confidence = compute_smart_confidence(
                    curr_frame=curr_input_np.astype(np.uint8),
                    flow=flow,
                    warped_prev_output=warped_prev,
                    flow_threshold=smart_flow_threshold,
                    warp_threshold=smart_warp_threshold,
                    edge_dilation=smart_edge_dilation,
                    final_erosion=11,
                )
            motion_factor = combined_confidence
        elif static_only_mode:
            # CLEAN & SIMPLE: Binary mask, only truly static pixels
            effective_threshold = min(static_threshold, 0.3)
            combined_confidence = compute_static_only_confidence(
                flow=flow,
                static_threshold=effective_threshold,
                erosion_kernel=erosion_kernel,
            )
            motion_factor = combined_confidence
        else:
            # Multi-layer detection (previous approach)
            combined_confidence, motion_factor, _ = compute_motion_adaptive_confidence(
                flow=flow,
                prev_frame=prev_input_np,
                curr_frame=curr_input_np.astype(np.uint8),
                static_threshold=static_threshold,
                motion_threshold=motion_threshold,
                blur_kernel=1,  # Disabled by default to preserve sharp edges
                dilation_kernel=dilation_kernel,
            )

        # EMA weight: decay^i * alpha, adjusted by motion-adaptive confidence
        # i=0 is most recent, i=len-1 is oldest
        base_weight = alpha * (decay ** i)
        weight = base_weight * combined_confidence
        weight = weight[:, :, np.newaxis]  # Add channel dim

        accumulated_warped += weight * warped_prev.astype(np.float32)
        accumulated_weight += weight

        # Track motion factor from most recent frame for debug
        if i == 0:
            accumulated_motion = motion_factor

    # Normalize accumulated warped by total weight (per-pixel)
    # This gives us the weighted average of warped previous outputs
    safe_weight = np.maximum(accumulated_weight, 1e-6)
    blended_warped = accumulated_warped / safe_weight

    # Cap total injection weight at alpha (don't over-inject)
    # This ensures we don't inject more than alpha of the temporal hint
    total_weight = np.minimum(accumulated_weight, alpha)

    # Final blend: (1 - total_weight) * current + total_weight * blended_warped
    injected = (1 - total_weight) * curr_input_np + total_weight * blended_warped
    injected = np.clip(injected, 0, 255).astype(np.uint8)

    if return_debug:
        # Return blended warped output, weight map, and motion map for visualization
        blended_warped_uint8 = np.clip(blended_warped, 0, 255).astype(np.uint8)
        weight_map = np.clip(accumulated_weight[:, :, 0] / max(alpha, 1e-6) * 255, 0, 255).astype(np.uint8)
        motion_map = (accumulated_motion * 255).astype(np.uint8)  # White=static, Black=moving

        # Include smart_debug if available (for smart_mode or simple_mode)
        extra_debug = smart_debug if (smart_mode or simple_mode) else None
        return (
            Image.fromarray(injected),
            Image.fromarray(blended_warped_uint8),
            weight_map,
            motion_map,
            extra_debug,
        )

    return Image.fromarray(injected)


def blend_frames_simple(current: Image.Image, previous: Image.Image, alpha: float = 0.7) -> Image.Image:
    """
    Simple exponential moving average blending between frames.

    Args:
        current: Current frame
        previous: Previous frame
        alpha: Weight for current frame (0-1)

    Returns:
        Blended frame
    """
    return Image.blend(previous, current, alpha)


def difix_inference_with_latent_warping(
    pipe,
    input_frame: Image.Image,
    ref_frame: Image.Image,
    prev_output_latent: Optional[torch.Tensor],
    prev_input_frame: Optional[Image.Image],
    curr_input_frame: Image.Image,
    prompt: str = "remove degradation",
    timestep: int = 199,
    alpha: float = 0.7,
    motion_adaptive: bool = True,
) -> tuple:
    """
    Run Difix inference with latent warping for temporal consistency.

    This warps the previous output's latent representation using optical flow
    and blends it with the current input's latent before denoising. This is
    more principled than pixel-space blending as the diffusion model can
    correct any blending artifacts.

    Args:
        pipe: DifixPipeline instance
        input_frame: Current input frame (degraded)
        ref_frame: Reference frame (clean)
        prev_output_latent: Previous frame's output latent (before VAE decode)
        prev_input_frame: Previous input frame (for optical flow)
        curr_input_frame: Current input frame (for optical flow)
        prompt: Text prompt
        timestep: Diffusion timestep
        alpha: Blend weight for current frame's latent (vs warped previous)
        motion_adaptive: If True, reduce blending in high-motion areas

    Returns:
        Tuple of (output_image, output_latent) - latent is for next frame's warping
    """
    from diffusers.utils.torch_utils import randn_tensor

    device = pipe._execution_device
    dtype = pipe.unet.dtype

    # Preprocess images
    image = pipe.image_processor.preprocess(input_frame)
    ref_image = pipe.image_processor.preprocess(ref_frame)

    # Encode to latents
    image = image.to(device=device, dtype=dtype)
    ref_image = ref_image.to(device=device, dtype=dtype)

    with torch.no_grad():
        # Encode input image
        input_latent = pipe.vae.encode(image).latent_dist.sample()
        input_latent = input_latent * pipe.vae.config.scaling_factor

        # Encode reference image
        ref_latent = pipe.vae.encode(ref_image).latent_dist.sample()
        ref_latent = ref_latent * pipe.vae.config.scaling_factor

    # Apply latent warping if we have previous output
    if prev_output_latent is not None and prev_input_frame is not None:
        # Compute BACKWARD optical flow (curr -> prev) for proper warping
        prev_np = np.array(prev_input_frame)
        curr_np = np.array(curr_input_frame)
        flow = compute_optical_flow(curr_np, prev_np)  # BACKWARD flow!

        # Warp previous output latent to align with current
        warped_prev_latent = warp_latent_with_flow(prev_output_latent, flow)

        if motion_adaptive:
            # Compute confidence mask in latent space
            # Use flow magnitude to detect high-motion areas
            flow_mag = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
            flow_mag_norm = np.clip(flow_mag / 30.0, 0, 1)

            # Also compute warping error
            warped_prev_frame = warp_frame_with_flow(np.array(prev_input_frame), flow)
            color_error = np.mean(np.abs(warped_prev_frame.astype(np.float32) - curr_np.astype(np.float32)), axis=2) / 255.0

            # Confidence: high where motion is low and warping is accurate
            confidence = 1.0 - np.clip(color_error * 2 + flow_mag_norm * 0.5, 0, 1)

            # Smooth and resize confidence to latent resolution
            import cv2
            confidence = cv2.GaussianBlur(confidence.astype(np.float32), (15, 15), 0)

            H_latent, W_latent = input_latent.shape[2:]
            confidence_latent = np.array(Image.fromarray(confidence).resize((W_latent, H_latent), Image.BILINEAR))
            confidence_latent = torch.from_numpy(confidence_latent).unsqueeze(0).unsqueeze(0).to(device, dtype=dtype)

            # Adaptive alpha: use more of current latent where confidence is low
            adaptive_alpha = alpha + (1.0 - alpha) * (1.0 - confidence_latent)

            # Blend in latent space with adaptive weights
            input_latent = adaptive_alpha * input_latent + (1 - adaptive_alpha) * warped_prev_latent
        else:
            # Simple uniform blending in latent space
            input_latent = alpha * input_latent + (1 - alpha) * warped_prev_latent

    # Concatenate input and reference latents (as Difix expects)
    latents = torch.cat([input_latent, ref_latent], dim=0)

    # Encode prompt
    prompt_embeds, _ = pipe.encode_prompt(
        prompt,
        device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    )
    # Duplicate for input + reference
    prompt_embeds = torch.cat([prompt_embeds, prompt_embeds], dim=0)

    # Set up scheduler
    pipe.scheduler.set_timesteps(1, device=device)

    # Run denoising step
    with torch.no_grad():
        t = torch.tensor([timestep], device=device)

        # Predict noise
        noise_pred = pipe.unet(
            latents,
            t,
            encoder_hidden_states=prompt_embeds,
            return_dict=False,
        )[0]

        # Take only the input part (not reference)
        noise_pred_input = noise_pred[:1]
        latent_input = latents[:1]

        # Scheduler step
        output_latent = pipe.scheduler.step(noise_pred_input, timestep, latent_input, return_dict=False)[0]

        # Decode
        output_image = pipe.vae.decode(output_latent / pipe.vae.config.scaling_factor).sample
        output_image = (output_image / 2 + 0.5).clamp(0, 1)

    # Convert to PIL
    output_np = output_image.cpu().permute(0, 2, 3, 1).numpy()[0]
    output_np = (output_np * 255).astype(np.uint8)
    output_pil = Image.fromarray(output_np)

    return output_pil, output_latent


# =============================================================================
# Output Latent Blending Inference (Most Effective for Temporal Consistency)
# =============================================================================

def difix_with_output_latent_blending(
    pipe,
    input_frames: List[Image.Image],
    reference_frames: List[Image.Image],
    prompt: str = "remove degradation",
    timestep: int = 199,
    output_dir: Optional[str] = None,
    save_intermediate: bool = True,
    start_index: int = 0,
    blend_alpha: float = 0.75,
    motion_adaptive: bool = True,
    seed: Optional[int] = None,
    flow_model: str = 'raft',
    blend_frames: int = 1,
) -> List[Image.Image]:
    """
    Process video frames with OUTPUT latent blending for temporal consistency.

    This is the most effective approach because:
    1. Model sees the true input render (no corruption)
    2. Model produces output normally
    3. We blend OUTPUT latents before VAE decoding
    4. This smooths the semantic representation, not just pixels

    Args:
        pipe: DifixPipeline instance
        input_frames: List of input frames (degraded)
        reference_frames: List of reference frames (clean, one per input)
        prompt: Text prompt
        timestep: Diffusion timestep
        output_dir: Directory to save frames
        save_intermediate: Whether to save each frame
        start_index: Starting frame index for output naming
        blend_alpha: Weight for current frame's latent (0-1). Lower = more temporal smoothing.
        motion_adaptive: If True, reduce blending in high-motion areas
        seed: Random seed
        flow_model: Optical flow model ('waft', 'raft', or 'farneback')

    Returns:
        List of output frames
    """
    import cv2

    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    device = pipe._execution_device
    dtype = pipe.unet.dtype

    output_frames = []
    total_frames = len(input_frames)

    # Buffer for storing previous latents and input frames (for multi-frame blending)
    # Each entry is (output_latent, input_frame)
    prev_buffer = []  # Will store up to blend_frames entries

    if save_intermediate and output_dir:
        os.makedirs(output_dir, exist_ok=True)

    flow_model_names = {'waft': 'WAFT (SOTA 2025)', 'raft': 'RAFT (deep learning)', 'farneback': 'Farneback (classical)'}
    print(f"\nStarting Difix with OUTPUT latent blending on {total_frames} frames...")
    print(f"  Blend alpha: {blend_alpha} (lower = more smoothing)")
    print(f"  Blend frames: {blend_frames} (number of previous frames to blend)")
    print(f"  Motion adaptive: {motion_adaptive}")
    print(f"  Optical flow: {flow_model_names.get(flow_model, flow_model)}")
    print()

    # CRITICAL: Set up scheduler with custom timesteps BEFORE the loop
    # This configures the scheduler's internal state (alphas, sigmas, etc.)
    pipe.scheduler.set_timesteps(num_inference_steps=1, device=device)
    # Move alphas_cumprod to device (required for DDPM scheduler)
    # See: https://github.com/huggingface/diffusers/issues/issues with alphas_cumprod on CPU
    if hasattr(pipe.scheduler, 'alphas_cumprod'):
        pipe.scheduler.alphas_cumprod = pipe.scheduler.alphas_cumprod.to(device)
    # Use the provided timestep
    t = torch.tensor([timestep], device=device)
    print(f"  Scheduler timestep: {t.item()}")

    for idx in tqdm(range(total_frames), desc="Processing frames"):
        input_frame = input_frames[idx]
        ref_frame = reference_frames[idx]
        actual_frame_idx = start_index + idx

        # Ensure consistent size
        if input_frame.size != ref_frame.size:
            ref_frame = ref_frame.resize(input_frame.size, Image.LANCZOS)

        # Step 1: Run Difix EXACTLY like the pipeline does
        with torch.no_grad():
            # Preprocess images
            image = pipe.image_processor.preprocess(input_frame).to(device=device, dtype=dtype)
            ref_image = pipe.image_processor.preprocess(ref_frame).to(device=device, dtype=dtype)

            # CRITICAL: Concatenate images BEFORE encoding (exactly like pipeline line 1024-1025)
            # Pipeline does: torch.cat([image, ref_image], dim=0) THEN encodes
            combined_images = torch.cat([image, ref_image], dim=0)

            # Encode BOTH together in ONE call (like pipeline's prepare_latents)
            # This sets current_down_blocks with skip connections for BOTH images (batch=2)
            latents = pipe.vae.encode(combined_images).latent_dist.sample() * pipe.vae.config.scaling_factor

            # Encode prompt and duplicate for both images (like pipeline line 1034)
            prompt_embeds, _ = pipe.encode_prompt(prompt, device, 1, False)
            prompt_embeds = torch.cat([prompt_embeds, prompt_embeds], dim=0)

            # Scale model input (like pipeline line 1060)
            latent_model_input = pipe.scheduler.scale_model_input(latents, t)

            # Run UNet on BOTH latents (like pipeline line 1063-1071)
            noise_pred = pipe.unet(latent_model_input, t, encoder_hidden_states=prompt_embeds, return_dict=False)[0]

            # Scheduler step on BOTH latents (like pipeline line 1083)
            # Pipeline runs scheduler on full batch, not just input!
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

            # Set skip connections AFTER scheduler step (like pipeline line 1085)
            # These are batch=2 skip connections from encoding both images together
            pipe.vae.decoder.incoming_skip_acts = pipe.vae.encoder.current_down_blocks

            # Split latents - take only INPUT part (like pipeline line 1104-1105)
            # This is done AFTER denoising, not during
            output_latent = latents.chunk(2, dim=0)[0]

        # Step 2: Blend with previous output latents (if available)
        if len(prev_buffer) > 0:
            curr_np = np.array(input_frame)
            H_latent, W_latent = output_latent.shape[2:]

            # Warp each previous latent to current frame and compute blending weights
            warped_latents = []
            weights = []

            for i, (prev_latent, prev_frame) in enumerate(prev_buffer):
                # Compute BACKWARD optical flow (curr -> prev) for proper warping
                # Backward flow tells us: for each pixel in curr, where did it come from in prev?
                # This allows correct sampling: output[y,x] = prev[y + flow_y, x + flow_x]
                prev_np = np.array(prev_frame)
                flow = compute_optical_flow(curr_np, prev_np, flow_model=flow_model)  # BACKWARD flow!

                # Warp previous output latent
                warped_prev_latent = warp_latent_with_flow(prev_latent, flow)
                warped_latents.append(warped_prev_latent)

                if motion_adaptive:
                    # Compute per-pixel confidence for this frame
                    flow_mag = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
                    flow_mag_norm = np.clip(flow_mag / 30.0, 0, 1)

                    warped_prev_frame = warp_frame_with_flow(prev_np, flow)
                    color_error = np.mean(np.abs(warped_prev_frame.astype(np.float32) - curr_np.astype(np.float32)), axis=2) / 255.0

                    confidence = 1.0 - np.clip(color_error * 2 + flow_mag_norm * 0.5, 0, 1)
                    confidence = cv2.GaussianBlur(confidence.astype(np.float32), (15, 15), 0)

                    confidence_latent = np.array(Image.fromarray(confidence).resize((W_latent, H_latent), Image.BILINEAR))
                    confidence_latent = torch.from_numpy(confidence_latent).unsqueeze(0).unsqueeze(0).to(device, dtype=dtype)

                    # Weight decays with distance (more recent frames have higher base weight)
                    # i=0 is most recent, i=len-1 is oldest
                    decay_factor = (1.0 - blend_alpha) ** (i + 1)
                    weights.append(decay_factor * confidence_latent)
                else:
                    # Exponential decay weights: most recent frame gets highest weight
                    decay_factor = (1.0 - blend_alpha) ** (i + 1)
                    weights.append(decay_factor)

            # Compute blended latent
            # Weight for current frame is blend_alpha, remaining (1-blend_alpha) is distributed to previous frames
            if motion_adaptive:
                # Sum of all previous weights
                total_prev_weight = sum(weights)
                # Normalize so that current + all previous = 1
                # current_weight + total_prev_weight should equal 1, but we use alpha directly
                final_latent = blend_alpha * output_latent
                for warped_lat, w in zip(warped_latents, weights):
                    final_latent = final_latent + w * warped_lat
                # Clamp to ensure weights don't exceed 1 in any pixel
                # Actually, let's normalize properly
                total_weight = blend_alpha + total_prev_weight
                final_latent = final_latent / total_weight.clamp(min=0.1)
            else:
                # Simple exponential blend: current * alpha + sum of decay-weighted previous
                total_prev_weight = sum(weights)
                # Normalize weights so they sum to (1 - blend_alpha)
                if total_prev_weight > 0:
                    norm_factor = (1.0 - blend_alpha) / total_prev_weight
                    weights = [w * norm_factor for w in weights]

                final_latent = blend_alpha * output_latent
                for warped_lat, w in zip(warped_latents, weights):
                    final_latent = final_latent + w * warped_lat
        else:
            final_latent = output_latent

        # Step 3: Decode blended latent
        with torch.no_grad():
            decoded = pipe.vae.decode(final_latent / pipe.vae.config.scaling_factor).sample
            decoded = (decoded / 2 + 0.5).clamp(0, 1)

        # Convert to PIL
        output_np = decoded.cpu().permute(0, 2, 3, 1).numpy()[0]
        output_np = (output_np * 255).astype(np.uint8)
        output_pil = Image.fromarray(output_np)

        # Ensure output matches input size
        if output_pil.size != input_frame.size:
            output_pil = output_pil.resize(input_frame.size, Image.LANCZOS)

        output_frames.append(output_pil)

        # Store current frame in buffer (FIFO, keep only last blend_frames entries)
        prev_buffer.insert(0, (output_latent.clone(), input_frame))  # Insert at front (most recent)
        if len(prev_buffer) > blend_frames:
            prev_buffer.pop()  # Remove oldest

        # Save intermediate
        if save_intermediate and output_dir:
            output_pil.save(os.path.join(output_dir, f"frame_{actual_frame_idx:04d}.png"))

    print(f"\nCompleted processing {len(output_frames)} frames with output latent blending")
    return output_frames


# =============================================================================
# Input Injection Inference
# =============================================================================

def difix_with_input_injection(
    pipe,
    input_frames: List[Image.Image],
    reference_frames: List[Image.Image],
    prompt: str = "remove degradation",
    timestep: int = 199,
    output_dir: Optional[str] = None,
    save_intermediate: bool = True,
    start_index: int = 0,
    inject_alpha: float = 0.2,
    inject_frames: int = 5,
    inject_decay: float = 0.5,
    static_threshold: float = 1.5,
    motion_threshold: float = 6.0,
    dilation_kernel: int = 11,
    static_only_mode: bool = False,
    erosion_kernel: int = 15,
    smart_mode: bool = False,
    smart_flow_threshold: float = 0.5,
    smart_warp_threshold: float = 10.0,
    smart_edge_dilation: int = 25,
    simple_mode: bool = False,
    simple_max_error: float = 30.0,
    seed: Optional[int] = None,
    debug_warp: bool = True,  # Temporarily enabled for debugging
    flow_model: str = 'raft',
) -> List[Image.Image]:
    """
    Process video frames by injecting warped previous clean outputs into current input render.

    Uses motion-adaptive injection:
    - Static background regions receive heavy injection (up to inject_alpha)
    - Moving regions (humans) receive minimal injection to prevent ghosting
    - EMA-style blending of up to `inject_frames` previous frames
    - Dilation creates safety margin around moving objects to prevent edge ghosting

    Args:
        pipe: DifixPipeline instance
        input_frames: List of input frames (degraded)
        reference_frames: List of reference frames (clean, one per input)
        prompt: Text prompt
        timestep: Diffusion timestep
        output_dir: Directory to save frames
        save_intermediate: Whether to save each frame
        start_index: Starting frame index for output naming
        inject_alpha: Max weight for injection (0-1). Can be higher (0.3-0.6) since
                      moving regions automatically get near-zero injection.
        inject_frames: Number of previous frames to blend (1-5). Default: 5
        inject_decay: Decay factor for older frames (0-1). Default: 0.5
                      Higher decay = older frames contribute more
        static_threshold: Flow magnitude below this is static (full injection). Default: 1.5
        motion_threshold: Flow magnitude above this is moving (no injection). Default: 6.0
        dilation_kernel: Kernel size for dilating motion mask to create safety margin
                         around moving objects. Prevents ghosting at edges. Default: 11
        seed: Random seed

    Returns:
        List of output frames
    """
    # Set seed
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    device = pipe.device
    dtype = pipe.unet.dtype

    output_frames = []
    total_frames = len(input_frames)

    # Buffer for previous frames: [(output, input), ...] most recent first
    # Limited to inject_frames entries
    prev_buffer = []

    # Create output directory
    if save_intermediate and output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Setup scheduler
    pipe.scheduler.set_timesteps(1)
    if hasattr(pipe.scheduler, 'alphas_cumprod'):
        pipe.scheduler.alphas_cumprod = pipe.scheduler.alphas_cumprod.to(device)
    t = torch.tensor([timestep], device=device)

    print(f"\nProcessing {total_frames} frames with motion-adaptive EMA input injection:")
    print(f"  Alpha (max weight): {inject_alpha}")
    print(f"  Frames to blend: {inject_frames}")
    print(f"  Decay factor: {inject_decay}")
    if simple_mode:
        print(f"  Mode: SIMPLE (warp quality only, max_error={simple_max_error})")
    elif smart_mode:
        print(f"  Mode: SMART (flow<{smart_flow_threshold}px + warp<{smart_warp_threshold} + edge>{smart_edge_dilation}px)")
    elif static_only_mode:
        print(f"  Mode: STATIC-ONLY (binary, erosion={erosion_kernel}px)")
        print(f"  Static threshold: 0.3 pixels (hard cutoff)")
    else:
        print(f"  Mode: Multi-layer (dilation={dilation_kernel}px)")
        print(f"  Static threshold: {static_threshold} pixels (below = full injection)")
        print(f"  Motion threshold: {motion_threshold} pixels (above = no injection)")
    print(f"  Weight distribution: {', '.join([f't-{i+1}: {inject_alpha * (inject_decay ** i):.3f}' for i in range(min(inject_frames, 5))])}")
    print()

    for idx in tqdm(range(total_frames), desc="Processing frames"):
        input_frame = input_frames[idx]
        ref_frame = reference_frames[idx]
        actual_frame_idx = start_index + idx

        # Ensure consistent size
        if input_frame.size != ref_frame.size:
            ref_frame = ref_frame.resize(input_frame.size, Image.LANCZOS)

        # Step 1: Inject previous outputs into current input using motion-adaptive blending
        if len(prev_buffer) > 0:
            if inject_frames == 1:
                # Single frame injection
                prev_output, prev_input = prev_buffer[0]
                if debug_warp:
                    (injected_input, warped_prev, flow_viz,
                     motion_viz, confidence_viz, alpha_viz) = inject_previous_output(
                        current_input=input_frame,
                        previous_output=prev_output,
                        previous_input=prev_input,
                        alpha=inject_alpha,
                        static_threshold=static_threshold,
                        motion_threshold=motion_threshold,
                        dilation_kernel=dilation_kernel,
                        return_debug=True,
                        static_only_mode=static_only_mode,
                        erosion_kernel=erosion_kernel,
                        smart_mode=smart_mode,
                        smart_flow_threshold=smart_flow_threshold,
                        smart_warp_threshold=smart_warp_threshold,
                        smart_edge_dilation=smart_edge_dilation,
                    )
                    # Save debug images
                    debug_dir = os.path.join(output_dir, "debug_warp")
                    os.makedirs(debug_dir, exist_ok=True)
                    warped_prev.save(os.path.join(debug_dir, f"warped_{actual_frame_idx:04d}.png"))
                    injected_input.save(os.path.join(debug_dir, f"injected_{actual_frame_idx:04d}.png"))
                    flow_viz.save(os.path.join(debug_dir, f"flow_{actual_frame_idx:04d}.png"))
                    motion_viz.save(os.path.join(debug_dir, f"motion_{actual_frame_idx:04d}.png"))
                    confidence_viz.save(os.path.join(debug_dir, f"confidence_{actual_frame_idx:04d}.png"))
                    alpha_viz.save(os.path.join(debug_dir, f"alpha_{actual_frame_idx:04d}.png"))
                    input_frame.save(os.path.join(debug_dir, f"input_{actual_frame_idx:04d}.png"))
                else:
                    injected_input = inject_previous_output(
                        current_input=input_frame,
                        previous_output=prev_output,
                        previous_input=prev_input,
                        alpha=inject_alpha,
                        static_threshold=static_threshold,
                        motion_threshold=motion_threshold,
                        dilation_kernel=dilation_kernel,
                        static_only_mode=static_only_mode,
                        erosion_kernel=erosion_kernel,
                        smart_mode=smart_mode,
                        smart_flow_threshold=smart_flow_threshold,
                        smart_warp_threshold=smart_warp_threshold,
                        smart_edge_dilation=smart_edge_dilation,
                    )
            else:
                # Multi-frame EMA injection
                if debug_warp:
                    injected_input, blended_warped, weight_map, motion_map, extra_debug = inject_previous_outputs_ema(
                        current_input=input_frame,
                        prev_buffer=prev_buffer,
                        alpha=inject_alpha,
                        decay=inject_decay,
                        static_threshold=static_threshold,
                        motion_threshold=motion_threshold,
                        dilation_kernel=dilation_kernel,
                        return_debug=True,
                        static_only_mode=static_only_mode,
                        erosion_kernel=erosion_kernel,
                        smart_mode=smart_mode,
                        smart_flow_threshold=smart_flow_threshold,
                        smart_warp_threshold=smart_warp_threshold,
                        smart_edge_dilation=smart_edge_dilation,
                        simple_mode=simple_mode,
                        simple_max_error=simple_max_error,
                        flow_model=flow_model,
                    )
                    # Save debug images
                    debug_dir = os.path.join(output_dir, "debug_warp")
                    os.makedirs(debug_dir, exist_ok=True)
                    blended_warped.save(os.path.join(debug_dir, f"blended_warped_{actual_frame_idx:04d}.png"))
                    injected_input.save(os.path.join(debug_dir, f"injected_{actual_frame_idx:04d}.png"))
                    Image.fromarray(weight_map).save(os.path.join(debug_dir, f"weight_map_{actual_frame_idx:04d}.png"))
                    Image.fromarray(motion_map).save(os.path.join(debug_dir, f"motion_{actual_frame_idx:04d}.png"))
                    input_frame.save(os.path.join(debug_dir, f"input_{actual_frame_idx:04d}.png"))

                    # Save extra smart_mode debug images if available
                    if extra_debug is not None:
                        for key, val in extra_debug.items():
                            Image.fromarray(val).save(os.path.join(debug_dir, f"{key}_{actual_frame_idx:04d}.png"))
                else:
                    injected_input = inject_previous_outputs_ema(
                        current_input=input_frame,
                        prev_buffer=prev_buffer,
                        alpha=inject_alpha,
                        decay=inject_decay,
                        static_threshold=static_threshold,
                        motion_threshold=motion_threshold,
                        dilation_kernel=dilation_kernel,
                        static_only_mode=static_only_mode,
                        erosion_kernel=erosion_kernel,
                        smart_mode=smart_mode,
                        smart_flow_threshold=smart_flow_threshold,
                        smart_warp_threshold=smart_warp_threshold,
                        smart_edge_dilation=smart_edge_dilation,
                        simple_mode=simple_mode,
                        simple_max_error=simple_max_error,
                        flow_model=flow_model,
                    )
        else:
            # First frame - no injection
            injected_input = input_frame

        # Step 2: Run Difix with injected input
        with torch.no_grad():
            # Preprocess images
            image = pipe.image_processor.preprocess(injected_input).to(device=device, dtype=dtype)
            ref_image = pipe.image_processor.preprocess(ref_frame).to(device=device, dtype=dtype)

            # Concatenate and encode
            combined_images = torch.cat([image, ref_image], dim=0)
            latents = pipe.vae.encode(combined_images).latent_dist.sample() * pipe.vae.config.scaling_factor

            # Encode prompt
            prompt_embeds, _ = pipe.encode_prompt(prompt, device, 1, False)
            prompt_embeds = torch.cat([prompt_embeds, prompt_embeds], dim=0)

            # Run UNet
            latent_model_input = pipe.scheduler.scale_model_input(latents, t)
            noise_pred = pipe.unet(latent_model_input, t, encoder_hidden_states=prompt_embeds, return_dict=False)[0]

            # Scheduler step
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

            # Set skip connections
            pipe.vae.decoder.incoming_skip_acts = pipe.vae.encoder.current_down_blocks

            # Split and decode
            output_latent = latents.chunk(2, dim=0)[0]
            decoded = pipe.vae.decode(output_latent / pipe.vae.config.scaling_factor).sample
            decoded = (decoded / 2 + 0.5).clamp(0, 1)

        # Convert to PIL - use [0] indexing instead of squeeze for robustness
        output_np = (decoded[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        output_pil = Image.fromarray(output_np)
        output_frames.append(output_pil)

        # Save output
        if save_intermediate and output_dir:
            output_pil.save(os.path.join(output_dir, f"frame_{actual_frame_idx:04d}.png"))

        # Update buffer: insert at front (most recent), limit to inject_frames
        prev_buffer.insert(0, (output_pil, input_frame))  # Store original input render
        if len(prev_buffer) > inject_frames:
            prev_buffer.pop()  # Remove oldest

    print(f"\nCompleted processing {len(output_frames)} frames with EMA input injection")
    return output_frames


# =============================================================================
# Attention Injection Inference
# =============================================================================

def difix_with_attention_injection(
    pipe,
    input_frames: List[Image.Image],
    reference_frames: List[Image.Image],
    prompt: str = "remove degradation",
    timestep: int = 199,
    output_dir: Optional[str] = None,
    save_intermediate: bool = True,
    start_index: int = 0,
    injection_weight: float = 1.0,
    seed: Optional[int] = None,
    debug: bool = False,
) -> List[Image.Image]:
    """
    Process video frames using attention injection for temporal consistency.

    This is the most principled approach:
    - Model still sees current input render (keeps the current render as evidence)
    - Model still uses current reference (knows target appearance)
    - BUT attention K,V are injected from PREVIOUS frame (warped by flow)
    - This forces consistent attention patterns -> consistent outputs

    Rolling anchor approach:
    - Frame 0: Process normally, store K,V
    - Frame N: Inject K,V from frame N-1 (warped by flow N-1->N), then store new K,V
    - Each frame becomes the anchor for the next frame

    Args:
        pipe: DifixPipeline instance
        input_frames: List of input frames (degraded)
        reference_frames: List of reference frames (clean, one per input)
        prompt: Text prompt
        timestep: Diffusion timestep
        output_dir: Directory to save frames
        save_intermediate: Whether to save each frame
        start_index: Starting frame index for output naming
        injection_weight: Blend weight for injection (1.0 = full injection)
        seed: Random seed
        debug: Enable debug output to diagnose injection

    Returns:
        List of output frames
    """
    if not ATTENTION_INJECTION_AVAILABLE:
        raise RuntimeError("Attention injection not available. Check temporal_attention_injection.py")

    # Set seed
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    # Enable debug mode if requested
    if debug:
        set_debug(True)

    # Setup temporal attention processors
    temporal_processors = setup_temporal_attention(
        pipe,
        injection_weight=injection_weight,
        num_views=2,
        debug=debug,
    )

    output_frames = []
    total_frames = len(input_frames)
    prev_input = None  # Previous frame's input (for flow computation)

    # Create output directory
    if save_intermediate and output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Set image size for correct spatial dimension inference
    # PIL Image.size returns (width, height), we need (height, width)
    first_frame = input_frames[0]
    image_size = (first_frame.size[1], first_frame.size[0])  # (H, W)
    set_all_image_sizes(temporal_processors, image_size)

    print(f"\nStarting Difix with attention injection on {total_frames} frames...")
    print(f"  Mode: Rolling anchor (each frame uses previous frame's K,V)")
    print(f"  Injection weight: {injection_weight}")
    print(f"  Image size: {image_size[1]}x{image_size[0]} (WxH)")
    if debug:
        print(f"  DEBUG MODE ENABLED")
    print()

    for idx in tqdm(range(total_frames), desc="Processing frames"):
        input_frame = input_frames[idx]
        ref_frame = reference_frames[idx]
        actual_frame_idx = start_index + idx

        # Ensure consistent size
        if input_frame.size != ref_frame.size:
            ref_frame = ref_frame.resize(input_frame.size, Image.LANCZOS)

        if idx == 0:
            # First frame: process normally and store K,V
            set_all_modes(temporal_processors, 'store')

            with torch.no_grad():
                output = pipe(
                    prompt=prompt,
                    image=input_frame,
                    ref_image=ref_frame,
                    num_inference_steps=1,
                    timesteps=[timestep],
                    guidance_scale=0.0,
                ).images[0]

        else:
            # Subsequent frames: inject K,V from previous frame (warped)
            # and store current frame's K,V for next frame (efficient single pass)

            # Compute BACKWARD optical flow (curr -> prev) for proper warping
            flow = compute_optical_flow(
                np.array(input_frame),  # curr
                np.array(prev_input)    # prev - BACKWARD flow!
            )

            # Set flow and use 'inject_and_store' mode for efficient rolling anchor:
            # - Warp and inject previous frame's K,V for attention computation
            # - Compute and store current frame's fresh K,V for next frame
            # This achieves both in a single forward pass!
            set_all_flows(temporal_processors, flow)
            set_all_modes(temporal_processors, 'inject_and_store')

            with torch.no_grad():
                output = pipe(
                    prompt=prompt,
                    image=input_frame,
                    ref_image=ref_frame,
                    num_inference_steps=1,
                    timesteps=[timestep],
                    guidance_scale=0.0,
                ).images[0]

        # Update previous input for next iteration
        prev_input = input_frame

        # Ensure output size matches input
        if output.size != input_frame.size:
            output = output.resize(input_frame.size, Image.LANCZOS)

        output_frames.append(output)

        # Save intermediate
        if save_intermediate and output_dir:
            output.save(os.path.join(output_dir, f"frame_{actual_frame_idx:04d}.png"))

    # Reset to normal mode
    set_all_modes(temporal_processors, 'normal')

    # Print debug summary if enabled
    if debug:
        print_debug_summary(temporal_processors)
        set_debug(False)  # Reset debug mode

    print(f"\nCompleted processing {len(output_frames)} frames with attention injection")
    return output_frames


# =============================================================================
# Training Checkpoint Loading
# =============================================================================

def load_training_checkpoint(pipe: DifixPipeline, checkpoint_path: str, device: str = "cuda"):
    """
    Load a training checkpoint (.pkl) and apply LoRA weights to a DifixPipeline.

    Training checkpoints contain:
    - state_dict_vae: LoRA + skip_conv weights for VAE
    - state_dict_unet: LoRA weights for UNet (if using UNet LoRA)
    - rank_vae, vae_lora_target_modules: VAE LoRA config
    - rank_unet, unet_lora_target_modules: UNet LoRA config (if present)
    - pretrained_path: Original base model path (for resuming training)

    Args:
        pipe: DifixPipeline instance (already loaded with base model)
        checkpoint_path: Path to training checkpoint (.pkl file)
        device: Device to load weights on

    Returns:
        Modified pipeline with LoRA weights applied
    """
    print(f"Loading training checkpoint: {checkpoint_path}")
    sd = torch.load(checkpoint_path, map_location="cpu")

    # Check if this checkpoint has a stored pretrained_path (meaning it's a LoRA-only checkpoint)
    if "pretrained_path" in sd:
        print(f"  Checkpoint was trained from: {sd['pretrained_path']}")

    # Apply VAE LoRA if present
    if "state_dict_vae" in sd and "rank_vae" in sd:
        print(f"  Applying VAE LoRA (rank={sd['rank_vae']})")

        # Check if VAE already has the adapter
        try:
            vae_lora_config = LoraConfig(
                r=sd["rank_vae"],
                init_lora_weights="gaussian",
                target_modules=sd["vae_lora_target_modules"]
            )
            pipe.vae.add_adapter(vae_lora_config, adapter_name="vae_skip")
        except ValueError as e:
            if "already exists" in str(e):
                print(f"    VAE adapter already exists, loading weights directly")
            else:
                raise

        # Load VAE weights (LoRA + skip_conv)
        _sd_vae = pipe.vae.state_dict()
        loaded_keys = 0
        missing_keys = []
        for k in sd["state_dict_vae"]:
            if k in _sd_vae:
                _sd_vae[k] = sd["state_dict_vae"][k]
                loaded_keys += 1
            else:
                missing_keys.append(k)
        pipe.vae.load_state_dict(_sd_vae)
        print(f"    Loaded {loaded_keys}/{len(sd['state_dict_vae'])} VAE keys")
        if missing_keys and len(missing_keys) <= 5:
            print(f"    Missing keys: {missing_keys}")

    # Apply UNet LoRA if present
    has_unet_lora = "rank_unet" in sd and sd["rank_unet"] is not None and sd["rank_unet"] > 0
    if has_unet_lora:
        print(f"  Applying UNet LoRA (rank={sd['rank_unet']}, {len(sd.get('unet_lora_target_modules', []))} target modules)")

        # Check if UNet already has the adapter
        try:
            unet_lora_config = LoraConfig(
                r=sd["rank_unet"],
                init_lora_weights="gaussian",
                target_modules=sd["unet_lora_target_modules"]
            )
            pipe.unet.add_adapter(unet_lora_config, adapter_name="unet_lora")
        except ValueError as e:
            if "already exists" in str(e):
                print(f"    UNet adapter already exists, loading weights directly")
            else:
                raise

        # Load UNet LoRA weights
        _sd_unet = pipe.unet.state_dict()
        loaded_keys = 0
        missing_keys = []
        for k in sd["state_dict_unet"]:
            if k in _sd_unet:
                _sd_unet[k] = sd["state_dict_unet"][k]
                loaded_keys += 1
            else:
                missing_keys.append(k)
        pipe.unet.load_state_dict(_sd_unet)
        print(f"    Loaded {loaded_keys}/{len(sd['state_dict_unet'])} UNet keys")
        if missing_keys and len(missing_keys) <= 5:
            print(f"    Missing keys: {missing_keys}")
        elif missing_keys:
            print(f"    WARNING: {len(missing_keys)} keys not found in model!")

    print("  Training checkpoint loaded successfully")
    return pipe


# =============================================================================
# Main Inference Function
# =============================================================================

def difix_iterative_inference(
    pipe: DifixPipeline,
    input_frames: List[Image.Image],
    initial_reference: Optional[Image.Image] = None,
    prompt: str = "remove degradation",
    timestep: int = 199,
    output_dir: Optional[str] = None,
    save_intermediate: bool = True,
    start_index: int = 0,
    mode: int = 2,
    reference_frames: Optional[List[Image.Image]] = None,
    # Temporal consistency options
    temporal_blend_alpha: Optional[float] = None,
    optical_flow_blend_alpha: Optional[float] = None,
    latent_warp_alpha: Optional[float] = None,
    motion_adaptive: bool = True,
    seed: Optional[int] = None,
) -> List[Image.Image]:
    """
    Perform Difix inference on video frames with optional temporal consistency.

    Three modes are available:
    - Mode 1 (Fixed Reference): All frames use the same initial reference
    - Mode 2 (Propagating Reference): Each output becomes the reference for the next frame
    - Mode 3 (Per-Frame Reference): Each frame uses its corresponding reference from reference_frames list

    Args:
        pipe: Initialized DifixPipeline
        input_frames: List of input frames (PIL Images)
        initial_reference: Clean reference image for mode 1 and 2
        prompt: Text prompt for Difix (default: "remove degradation")
        timestep: Diffusion timestep (default: 199)
        output_dir: Directory to save individual output frames
        save_intermediate: Whether to save each frame as it's processed
        start_index: Starting frame index for output naming (default: 0)
        mode: Reference mode - 1 for fixed, 2 for propagating, 3 for per-frame (default: 2)
        reference_frames: List of reference images for mode 3 (one per input frame)
        temporal_blend_alpha: If set, blend output with previous using EMA (alpha = current weight)
        optical_flow_blend_alpha: If set, warp prev output with flow and blend (pixel space)
        latent_warp_alpha: If set, warp prev output latent with flow and blend (latent space)
        motion_adaptive: If True, reduce blending in high-motion/unreliable flow areas
        seed: Random seed for reproducibility

    Returns:
        List of output frames (PIL Images)
    """
    output_frames = []
    current_reference = initial_reference
    total_frames = len(input_frames)
    previous_output = None
    previous_input = None
    previous_output_latent = None  # For latent warping

    # Set seed for reproducibility
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        np.random.seed(seed)
        print(f"  Random seed: {seed}")

    # Validate mode requirements
    if mode in [1, 2] and initial_reference is None:
        raise ValueError("Mode 1 and 2 require --reference_image to be specified")
    if mode == 3 and (reference_frames is None or len(reference_frames) == 0):
        raise ValueError("Mode 3 requires --reference_dir with reference images")
    if mode == 3 and len(reference_frames) != total_frames:
        raise ValueError(f"Mode 3 requires {total_frames} reference images, but got {len(reference_frames)}")

    # Create output directory if saving intermediate results
    if save_intermediate and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        # Save the initial reference image for mode 1 and 2
        if initial_reference is not None:
            initial_reference.save(os.path.join(output_dir, "reference_initial.png"))

    # Mode description
    if mode == 1:
        mode_desc = "Mode 1 (Fixed Reference): All frames use initial reference"
    elif mode == 2:
        mode_desc = "Mode 2 (Propagating Reference): output[N-1] -> ref[N]"
    else:
        mode_desc = f"Mode 3 (Per-Frame Reference): Each frame uses its own reference ({total_frames} pairs)"

    print(f"\nStarting Difix inference on {total_frames} frames...")
    print(f"  {mode_desc}")
    print(f"  Prompt: '{prompt}'")
    print(f"  Timestep: {timestep}")
    print(f"  Start index: {start_index}")

    # Print temporal consistency settings
    if temporal_blend_alpha is not None:
        print(f"  Temporal blend (EMA): alpha={temporal_blend_alpha}")
    if optical_flow_blend_alpha is not None:
        print(f"  Optical flow blend (pixel): alpha={optical_flow_blend_alpha}, motion_adaptive={motion_adaptive}")
    if latent_warp_alpha is not None:
        print(f"  Latent warping (RECOMMENDED): alpha={latent_warp_alpha}, motion_adaptive={motion_adaptive}")
    print()

    for idx, input_frame in enumerate(tqdm(input_frames, desc="Processing frames")):
        # Calculate the actual frame index (preserves original video indices)
        actual_frame_idx = start_index + idx

        # Determine which reference to use based on mode
        if mode == 1:
            # Mode 1: Always use initial reference
            ref_to_use = initial_reference
        elif mode == 2:
            # Mode 2: Use propagating reference
            ref_to_use = current_reference
        else:
            # Mode 3: Use corresponding reference frame
            ref_to_use = reference_frames[idx]

        # Ensure consistent size between input and reference
        if input_frame.size != ref_to_use.size:
            ref_to_use = ref_to_use.resize(input_frame.size, Image.LANCZOS)

        # Choose inference method based on temporal consistency setting
        if latent_warp_alpha is not None:
            # Use latent warping (most principled approach)
            output, output_latent = difix_inference_with_latent_warping(
                pipe=pipe,
                input_frame=input_frame,
                ref_frame=ref_to_use,
                prev_output_latent=previous_output_latent if idx > 0 else None,
                prev_input_frame=previous_input if idx > 0 else None,
                curr_input_frame=input_frame,
                prompt=prompt,
                timestep=timestep,
                alpha=latent_warp_alpha,
                motion_adaptive=motion_adaptive,
            )
            previous_output_latent = output_latent
        else:
            # Standard inference
            with torch.no_grad():
                output = pipe(
                    prompt=prompt,
                    image=input_frame,
                    ref_image=ref_to_use,
                    num_inference_steps=1,
                    timesteps=[timestep],
                    guidance_scale=0.0,
                ).images[0]

            # Ensure output matches input size
            if output.size != input_frame.size:
                output = output.resize(input_frame.size, Image.LANCZOS)

            # Apply pixel-space temporal consistency (if enabled and not first frame)
            if idx > 0:
                # Option 1: Optical flow-based blending (pixel space)
                if optical_flow_blend_alpha is not None and previous_output is not None:
                    output = blend_with_optical_flow(
                        output, previous_output,
                        input_frame, previous_input,
                        alpha=optical_flow_blend_alpha,
                        motion_adaptive=motion_adaptive
                    )
                # Option 2: Simple EMA blending
                elif temporal_blend_alpha is not None and previous_output is not None:
                    output = blend_frames_simple(output, previous_output, alpha=temporal_blend_alpha)

        output_frames.append(output)

        # Save intermediate result with original frame index
        if save_intermediate and output_dir:
            output.save(os.path.join(output_dir, f"frame_{actual_frame_idx:04d}.png"))

        # Update for next iteration
        previous_output = output.copy()
        previous_input = input_frame
        current_reference = output  # For Mode 2

    print(f"\nCompleted processing {len(output_frames)} frames")
    print(f"  Output frame indices: {start_index} to {start_index + len(output_frames) - 1}")
    return output_frames


def main():
    parser = argparse.ArgumentParser(
        description="Difix Video Inference with Iterative Reference Propagation and Temporal Consistency",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Paper final rendered-video enhancement is exposed through:
  python -m studiorecon.enhancement.difix_final --input-video video.mp4 --reference-dir refs --output-dir out
        """
    )

    # Input arguments
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input_video",
        type=str,
        help="Path to input video file"
    )
    input_group.add_argument(
        "--input_frames_dir",
        type=str,
        help="Path to directory containing input frames"
    )

    parser.add_argument(
        "--reference_image",
        type=str,
        default=None,
        help="Path to clean reference image (required for mode 1 and 2)"
    )
    parser.add_argument(
        "--reference_dir",
        type=str,
        default=None,
        help="Path to directory containing reference images for mode 3 (one per input frame, sorted alphabetically)"
    )

    # Output arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save output frames"
    )
    parser.add_argument(
        "--no_save_video",
        action="store_true",
        help="Disable video output (video is saved by default)"
    )
    parser.add_argument(
        "--output_video_name",
        type=str,
        default="output.mp4",
        help="Name of output video file (default: output.mp4)"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="FPS for output video (default: same as input video, or 30 for image sequences)"
    )

    # Model arguments
    parser.add_argument(
        "--model_name",
        type=str,
        default="nvidia/difix_ref",
        help="HuggingFace model name (default: nvidia/difix_ref)"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to training checkpoint (.pkl) to load. This applies LoRA weights from training "
             "on top of the base model specified by --model_name. Use this to run inference with "
             "your fine-tuned model."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="remove degradation",
        help="Text prompt for Difix (default: 'remove degradation')"
    )
    parser.add_argument(
        "--timestep",
        type=int,
        default=199,
        help="Diffusion timestep (default: 199)"
    )

    # Processing arguments
    parser.add_argument(
        "--mode",
        type=int,
        default=2,
        choices=[1, 2, 3],
        help="Reference mode: "
             "1 = Fixed (use --reference_image for all frames), "
             "2 = Propagating (each output becomes next reference), "
             "3 = Per-Frame (use --reference_dir, one ref per input frame) [default: 2]"
    )
    parser.add_argument(
        "--start_frame",
        type=int,
        default=0,
        help="Start processing from this frame index in the video. "
             "Output files will preserve this index (e.g., start_frame=50 -> frame_0050.png). "
             "(default: 0)"
    )
    parser.add_argument(
        "--end_frame",
        type=int,
        default=-1,
        help="End processing at this frame index (exclusive), -1 for all frames (default: -1)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on (default: cuda)"
    )

    # ==========================================================================
    # Temporal Consistency Arguments
    # ==========================================================================
    consistency_group = parser.add_argument_group('Temporal Consistency Options')

    consistency_group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42, set to -1 to disable)"
    )

    consistency_group.add_argument(
        "--temporal_blend",
        type=float,
        default=None,
        metavar="ALPHA",
        help="Blend each output with previous output using EMA. "
             "ALPHA is weight for current frame (0-1). "
             "Higher = less smoothing, more responsive. "
             "Recommended: 0.6-0.8"
    )

    consistency_group.add_argument(
        "--temporal_smooth",
        type=float,
        default=None,
        metavar="SIGMA",
        help="Apply Gaussian smoothing across time dimension (post-processing). "
             "SIGMA is standard deviation. "
             "Higher = more smoothing. "
             "Recommended: 0.5-2.0"
    )

    consistency_group.add_argument(
        "--reference_blend",
        type=int,
        default=None,
        metavar="WINDOW",
        help="Blend each reference with temporal neighbors before use (Mode 3 only). "
             "WINDOW is number of frames to blend (odd number). "
             "Recommended: 3-5"
    )

    consistency_group.add_argument(
        "--optical_flow_blend",
        type=float,
        default=None,
        metavar="ALPHA",
        help="Warp previous output using optical flow and blend with current. "
             "ALPHA is weight for current frame (0-1). "
             "Best for scenes with motion. "
             "Recommended: 0.5-0.7"
    )

    consistency_group.add_argument(
        "--no_motion_adaptive",
        action="store_true",
        help="Disable motion-adaptive blending for optical flow. "
             "By default, blending is reduced in high-motion/unreliable areas."
    )

    consistency_group.add_argument(
        "--latent_warp",
        type=float,
        default=None,
        metavar="ALPHA",
        help="Warp previous output's LATENT using optical flow "
             "and blend with current input latent before denoising. "
             "ALPHA is weight for current frame (0-1). "
             "Recommended: 0.6-0.8"
    )

    consistency_group.add_argument(
        "--attention_injection",
        action="store_true",
        help="[MOST PRINCIPLED] Inject stored K,V from anchor frame into subsequent frames' attention. "
             "This forces consistent attention patterns while model still sees current input. "
             "Best for temporal consistency with dynamic content."
    )

    consistency_group.add_argument(
        "--injection_weight",
        type=float,
        default=1.0,
        help="Weight for attention injection (0-1). 1.0 = full injection, 0.5 = blend with fresh K,V. "
             "Use with --attention_injection. Default: 1.0"
    )

    consistency_group.add_argument(
        "--debug_injection",
        action="store_true",
        help="Enable debug output for attention injection. Prints detailed info about what's happening "
             "in each attention layer. Use with --attention_injection to diagnose issues."
    )

    consistency_group.add_argument(
        "--output_latent_blend",
        type=float,
        default=None,
        metavar="ALPHA",
        help="[MOST EFFECTIVE] Blend OUTPUT latents before VAE decoding for temporal consistency. "
             "Model processes input render normally, then OUTPUT latent is blended with warped previous. "
             "ALPHA is weight for current frame (0-1). Lower = more smoothing. "
             "Recommended: 0.6-0.8. This is the most effective method for reducing flicker."
    )

    consistency_group.add_argument(
        "--input_inject_alpha",
        type=float,
        default=None,
        metavar="ALPHA",
        help="Inject warped previous refined outputs into current input before processing. "
             "Uses EMA-style blending of multiple previous frames (see --inject_frames). "
             "This gives the model a temporal hint of what the clean scene should look like. "
             "ALPHA is base weight for most recent frame (0-1). Low values recommended: 0.1-0.3."
    )

    consistency_group.add_argument(
        "--inject_frames",
        type=int,
        default=5,
        metavar="N",
        help="Number of previous frames to blend for input injection. "
             "Use with --input_inject_alpha. Default: 5. "
             "Each frame is warped individually using optical flow. "
             "Higher values = more temporal smoothing but more computation."
    )

    consistency_group.add_argument(
        "--inject_decay",
        type=float,
        default=0.5,
        metavar="DECAY",
        help="Decay factor for EMA input injection (0-1). Use with --input_inject_alpha. "
             "Weight for frame t-i = alpha * decay^(i-1). Default: 0.5. "
             "Higher decay = older frames contribute more. "
             "Example weights with alpha=0.2, decay=0.5: t-1=0.200, t-2=0.100, t-3=0.050, ..."
    )

    consistency_group.add_argument(
        "--static_threshold",
        type=float,
        default=1.5,
        metavar="PIXELS",
        help="Motion-adaptive injection: flow magnitude below this is considered STATIC. "
             "Static regions receive full injection (up to alpha). Default: 1.5 pixels. "
             "Use with --input_inject_alpha."
    )

    consistency_group.add_argument(
        "--motion_threshold",
        type=float,
        default=6.0,
        metavar="PIXELS",
        help="Motion-adaptive injection: flow magnitude above this is considered MOVING. "
             "Moving regions (e.g., humans) receive NO injection to prevent ghosting. "
             "Default: 6.0 pixels. Use with --input_inject_alpha."
    )

    consistency_group.add_argument(
        "--dilation_kernel",
        type=int,
        default=11,
        metavar="PIXELS",
        help="Motion-adaptive injection: kernel size for dilating motion mask to create "
             "a safety margin around moving objects. This prevents ghosting at edges where "
             "optical flow estimation is uncertain. Default: 11 pixels. Set to 0 to disable. "
             "Use with --input_inject_alpha. (Not used with --static_only_mode)"
    )

    consistency_group.add_argument(
        "--static_only_mode",
        action="store_true",
        help="RECOMMENDED: Ultra-simple ghost prevention. Only inject into pixels with "
             "near-zero optical flow (<0.3 pixels). Uses binary mask with erosion instead "
             "of complex multi-layer detection. Much cleaner than default mode. "
             "Use with --input_inject_alpha."
    )

    consistency_group.add_argument(
        "--erosion_kernel",
        type=int,
        default=15,
        metavar="PIXELS",
        help="Static-only mode: kernel size for eroding static mask. Larger = more "
             "conservative = less chance of ghosting. Default: 15 pixels. "
             "Only used with --static_only_mode."
    )

    consistency_group.add_argument(
        "--smart_mode",
        action="store_true",
        help="SMART ghost prevention combining multiple signals: "
             "(1) flow < 0.5px, (2) warp error < 10, (3) far from edges > 25px. "
             "Only injects where ALL conditions are met. More reliable than flow-only. "
             "Use with --input_inject_alpha."
    )

    consistency_group.add_argument(
        "--smart_flow_threshold",
        type=float,
        default=0.5,
        metavar="PIXELS",
        help="Smart mode: max flow magnitude to be considered static. Default: 0.5 pixels."
    )

    consistency_group.add_argument(
        "--smart_warp_threshold",
        type=float,
        default=10.0,
        metavar="VALUE",
        help="Smart mode: max warp error (0-255) to be considered valid. Default: 10."
    )

    consistency_group.add_argument(
        "--smart_edge_dilation",
        type=int,
        default=25,
        metavar="PIXELS",
        help="Smart mode: stay this far from any image/flow edges. Default: 25 pixels."
    )

    consistency_group.add_argument(
        "--simple_mode",
        action="store_true",
        help="SIMPLE ghost prevention using warp quality only. "
             "Inject where warped previous matches current well, don't inject where it doesn't. "
             "Much simpler than smart_mode - no flow analysis needed. RECOMMENDED."
    )

    consistency_group.add_argument(
        "--simple_max_error",
        type=float,
        default=30.0,
        metavar="VALUE",
        help="Simple mode: max warp error (0-255) for full confidence. Default: 30."
    )

    consistency_group.add_argument(
        "--blend_frames",
        type=int,
        default=1,
        metavar="N",
        help="Number of previous frames to blend with current frame. "
             "Use with --output_latent_blend. Default: 1. "
             "Higher values = smoother but may introduce ghosting. Recommended: 1-3."
    )

    consistency_group.add_argument(
        "--flow_model",
        type=str,
        choices=['waft', 'raft', 'farneback'],
        default='raft',
        help="Optical flow model to use. "
             "'waft' = WAFT (SOTA 2025, best accuracy, requires checkpoint download). "
             "'raft' = RAFT (good accuracy, included in torchvision). "
             "'farneback' = Farneback (fast classical method, less accurate). "
             "Default: raft"
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load input frames
    print("Loading input frames...")
    input_fps = 30  # Default
    if args.input_video:
        input_frames, input_fps = load_video_frames(args.input_video)
    else:
        input_frames = load_frames_from_directory(args.input_frames_dir)

    # Use input FPS if not specified
    output_fps = args.fps if args.fps is not None else int(input_fps)

    # Apply frame range
    end_frame = args.end_frame if args.end_frame > 0 else len(input_frames)
    input_frames = input_frames[args.start_frame:end_frame]
    print(f"Processing frames {args.start_frame} to {end_frame} ({len(input_frames)} frames)")

    # Load reference image(s) based on mode
    reference_image = None
    reference_frames = None

    if args.mode in [1, 2]:
        # Mode 1 and 2 require a single reference image
        if args.reference_image is None:
            raise ValueError("Mode 1 and 2 require --reference_image to be specified")
        print(f"Loading reference image: {args.reference_image}")
        reference_image = Image.open(args.reference_image).convert('RGB')
    elif args.mode == 3:
        # Mode 3 requires a directory of reference images
        if args.reference_dir is None:
            raise ValueError("Mode 3 requires --reference_dir to be specified")
        print(f"Loading reference images from directory: {args.reference_dir}")
        reference_frames = load_frames_from_directory(args.reference_dir)

        # Apply the same frame range to reference frames
        reference_frames = reference_frames[args.start_frame:end_frame]

        if len(reference_frames) != len(input_frames):
            raise ValueError(
                f"Number of reference frames ({len(reference_frames)}) must match "
                f"number of input frames ({len(input_frames)})"
            )
        print(f"Loaded {len(reference_frames)} reference frames")

        # Apply reference blending if requested (Mode 3 only)
        if args.reference_blend is not None:
            reference_frames = blend_references_temporal(reference_frames, window=args.reference_blend)

    # Initialize Difix pipeline
    print(f"Loading Difix model: {args.model_name}")
    pipe = DifixPipeline.from_pretrained(args.model_name, trust_remote_code=True)
    pipe.set_progress_bar_config(disable=True)
    pipe.to(args.device)
    print("Base model loaded successfully")

    # Load training checkpoint if provided
    if args.checkpoint is not None:
        pipe = load_training_checkpoint(pipe, args.checkpoint, args.device)

    # Run inference
    seed = args.seed if args.seed >= 0 else None

    if args.output_latent_blend is not None:
        # Use output latent blending (most effective for temporal consistency)
        if args.mode != 3:
            raise ValueError("Output latent blending requires Mode 3 (per-frame reference). Use --mode 3 --reference_dir <dir>")

        output_frames = difix_with_output_latent_blending(
            pipe=pipe,
            input_frames=input_frames,
            reference_frames=reference_frames,
            prompt=args.prompt,
            timestep=args.timestep,
            output_dir=args.output_dir,
            save_intermediate=True,
            start_index=args.start_frame,
            blend_alpha=args.output_latent_blend,
            motion_adaptive=not args.no_motion_adaptive,
            seed=seed,
            flow_model=args.flow_model,
            blend_frames=args.blend_frames,
        )
    elif args.attention_injection:
        # Use attention injection
        if not ATTENTION_INJECTION_AVAILABLE:
            raise RuntimeError("Attention injection not available. Ensure temporal_attention_injection.py is in scripts/")

        if args.mode != 3:
            raise ValueError("Attention injection requires Mode 3 (per-frame reference). Use --mode 3 --reference_dir <dir>")

        output_frames = difix_with_attention_injection(
            pipe=pipe,
            input_frames=input_frames,
            reference_frames=reference_frames,
            prompt=args.prompt,
            timestep=args.timestep,
            output_dir=args.output_dir,
            save_intermediate=True,
            start_index=args.start_frame,
            injection_weight=args.injection_weight,
            seed=seed,
            debug=args.debug_injection,
        )
    elif args.input_inject_alpha is not None:
        # Use input injection - inject warped previous outputs into current input (EMA-style)
        if args.mode != 3:
            raise ValueError("Input injection requires Mode 3 (per-frame reference). Use --mode 3 --reference_dir <dir>")

        output_frames = difix_with_input_injection(
            pipe=pipe,
            input_frames=input_frames,
            reference_frames=reference_frames,
            prompt=args.prompt,
            timestep=args.timestep,
            output_dir=args.output_dir,
            save_intermediate=True,
            start_index=args.start_frame,
            inject_alpha=args.input_inject_alpha,
            inject_frames=args.inject_frames,
            inject_decay=args.inject_decay,
            static_threshold=args.static_threshold,
            motion_threshold=args.motion_threshold,
            dilation_kernel=args.dilation_kernel,
            static_only_mode=args.static_only_mode,
            erosion_kernel=args.erosion_kernel,
            smart_mode=args.smart_mode,
            smart_flow_threshold=args.smart_flow_threshold,
            smart_warp_threshold=args.smart_warp_threshold,
            smart_edge_dilation=args.smart_edge_dilation,
            simple_mode=args.simple_mode,
            simple_max_error=args.simple_max_error,
            seed=seed,
            flow_model=args.flow_model,
        )
    else:
        # Standard inference with optional temporal consistency
        output_frames = difix_iterative_inference(
            pipe=pipe,
            input_frames=input_frames,
            initial_reference=reference_image,
            prompt=args.prompt,
            timestep=args.timestep,
            output_dir=args.output_dir,
            save_intermediate=True,
            start_index=args.start_frame,
            mode=args.mode,
            reference_frames=reference_frames,
            temporal_blend_alpha=args.temporal_blend,
            optical_flow_blend_alpha=args.optical_flow_blend,
            latent_warp_alpha=args.latent_warp,
            motion_adaptive=not args.no_motion_adaptive,
            seed=seed,
        )

    # Apply post-processing temporal smoothing if requested
    if args.temporal_smooth is not None:
        print(f"\nApplying post-processing temporal smoothing (sigma={args.temporal_smooth})...")
        output_frames = temporal_gaussian_smooth(output_frames, sigma=args.temporal_smooth)

        # Re-save smoothed frames
        print("Re-saving smoothed frames...")
        for idx, frame in enumerate(tqdm(output_frames, desc="Saving smoothed frames")):
            actual_frame_idx = args.start_frame + idx
            frame.save(os.path.join(args.output_dir, f"frame_{actual_frame_idx:04d}.png"))

    # Save as video (enabled by default)
    if not args.no_save_video:
        video_path = os.path.join(args.output_dir, args.output_video_name)
        save_frames_as_video(output_frames, video_path, fps=output_fps)

    print("\nDone!")
    print(f"Output frames saved to: {args.output_dir}")
    if not args.no_save_video:
        print(f"Output video saved to: {os.path.join(args.output_dir, args.output_video_name)}")

    # Print summary of applied consistency methods
    print("\nTemporal consistency methods applied:")
    if args.output_latent_blend is not None:
        adaptive_str = "enabled" if not args.no_motion_adaptive else "disabled"
        print(f"  - OUTPUT LATENT BLENDING [MOST EFFECTIVE]")
        print(f"      Alpha: {args.output_latent_blend} (lower = more smoothing)")
        print(f"      Motion adaptive: {adaptive_str}")
    if args.attention_injection:
        print(f"  - ATTENTION INJECTION")
        print(f"      Mode: Rolling anchor (each frame uses previous frame's K,V)")
        print(f"      Injection weight: {args.injection_weight}")
    if args.reference_blend is not None:
        print(f"  - Reference blending (window={args.reference_blend})")
    if args.latent_warp is not None:
        adaptive_str = "enabled" if not args.no_motion_adaptive else "disabled"
        print(f"  - Latent blending (alpha={args.latent_warp}, motion_adaptive={adaptive_str})")
    if args.temporal_blend is not None:
        print(f"  - Output EMA blending (alpha={args.temporal_blend})")
    if args.optical_flow_blend is not None:
        adaptive_str = "enabled" if not args.no_motion_adaptive else "disabled"
        print(f"  - Optical flow blending - pixel (alpha={args.optical_flow_blend}, motion_adaptive={adaptive_str})")
    if args.input_inject_alpha is not None:
        print(f"  - Input injection - motion-adaptive EMA blending")
        print(f"      Alpha: {args.input_inject_alpha}, Frames: {args.inject_frames}, Decay: {args.inject_decay}")
        print(f"      Static threshold: {args.static_threshold}px, Motion threshold: {args.motion_threshold}px")
        print(f"      Dilation kernel: {args.dilation_kernel}px (safety margin)")
    if args.temporal_smooth is not None:
        print(f"  - Post-processing Gaussian smoothing (sigma={args.temporal_smooth})")
    if args.output_latent_blend is None and not args.attention_injection and args.input_inject_alpha is None and all(x is None for x in [args.reference_blend, args.temporal_blend, args.optical_flow_blend, args.temporal_smooth, args.latent_warp]):
        print("  - None (consider using --output_latent_blend 0.7 for best temporal consistency)")


if __name__ == "__main__":
    main()
