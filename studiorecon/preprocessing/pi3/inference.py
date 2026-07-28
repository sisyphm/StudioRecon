"""Pi3 model loading and inference."""

from __future__ import annotations

from pathlib import Path

import torch


def load_pi3_model(pi3_root: Path, device: str):
    """Load the Pi3 model from the local third-party checkout."""
    import sys

    if not pi3_root.exists():
        raise FileNotFoundError(f"Pi3 root not found: {pi3_root}")
    sys.path.insert(0, str(pi3_root))
    from pi3.models.pi3 import Pi3

    return Pi3.from_pretrained("yyfz233/Pi3").to(device).eval()


def run_pi3_inference(model, images: torch.Tensor, device: str, dtype: torch.dtype) -> dict:
    """Run Pi3 and recover dense points, depth, masks, and camera parameters."""
    from pi3.utils.geometry import depth_edge
    from moge.utils.geometry_torch import recover_focal_shift
    import utils3d

    images = images.to(device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=dtype, enabled=str(device).startswith("cuda")):
            predictions = model(images[None])

    points = predictions["points"][0]
    local_points = predictions["local_points"][0]
    depth_maps = local_points[:, :, :, 2]

    conf_masks = torch.sigmoid(predictions["conf"][..., 0]) > 0.1
    non_edge = ~depth_edge(predictions["local_points"][..., 2], rtol=0.03)
    masks = torch.logical_and(conf_masks, non_edge)[0]

    focals, _ = recover_focal_shift(local_points, conf_masks[0], downsample_size=(64, 64))
    height, width = local_points.shape[-3:-1]
    aspect_ratio = width / height
    fxs = focals / 2 * (1 + aspect_ratio**2) ** 0.5 / aspect_ratio * width
    fys = focals / 2 * (1 + aspect_ratio**2) ** 0.5 * height
    cxs = torch.full_like(fxs, width // 2)
    cys = torch.full_like(fys, height // 2)
    intrinsics = utils3d.torch.intrinsics_from_focal_center(fxs, fys, cxs, cys)

    c2ws = predictions["camera_poses"][0]
    w2cs = torch.linalg.inv(c2ws)

    return {
        "points": points,
        "depth_maps": depth_maps,
        "masks": masks,
        "Ks": intrinsics,
        "w2cs": w2cs,
        "imgs": images,
        "pi3_size": (height, width),
    }
