# Third-Party Components

StudioRecon is built on several research systems. The clean release keeps only
the components required for core reproduction.

Each component is fetched from its own upstream repository by
`scripts/bootstrap_third_party.sh` and remains under its own license. Nothing in
`third_party/` is redistributed by this repository.

## Required For Core Pipeline

| Path / package | Purpose | Upstream license |
| --- | --- | --- |
| `third_party/sam3` | Text-prompt human/background masks. | SAM License (Meta) |
| `third_party/segment-anything` | Per-person masks from merged keypoint prompts. | Apache-2.0 |
| `third_party/Pi3` | First-frame sparse-view reconstruction and depth export. | BSD-style |
| `third_party/GEN3C` | Dense generated views for reconstruction support. | Apache-2.0 |
| `third_party/ml-comotion` | Per-view SMPL tracking before multiview association. | Apple ML research license |
| `third_party/Difix3D` | DiFiX image refinement for GEN3C supervision frames. | NVIDIA License |
| `third_party/diff-gaussian-rasterization` | CUDA rasterizer used by Gaussian training and rendering. | Gaussian-Splatting License (non-commercial) |
| `third_party/diff-gaussian-rasterization/third_party/glm` | GLM headers the rasterizer compiles against (nested submodule). | MIT |
| `third_party/simple-knn` | CUDA KNN extension used by Gaussian initialization/training. | Gaussian-Splatting License (non-commercial) |
| `controlnet_aux` | DWPose 2D body/hand/face detections, installed by Python dependency. | Apache-2.0 |
| `mmengine` / `mmcv` / `mmdet` / `mmpose` | Detection and pose backends that `controlnet_aux`'s DWPose calls directly. | Apache-2.0 |
| `NLF` checkpoint | Multiview 3D SMPL fitting, configured in `docs/CHECKPOINTS.md`. | See upstream NLF release |

## Derived Source

The CUDA rasterizer is a modified build of the Inria 3D Gaussian Splatting
rasterizer. In addition to colour and radii it returns per-pixel depth and
accumulated alpha, and its backward pass propagates gradients for both. The
alpha output is the rendered silhouette that supervises the human mask loss, so
the stock upstream rasterizer cannot be substituted. It is tracked as a
submodule under this project's account to keep the exact revision available.

Parts of the Gaussian scene representation, renderer, and data loaders in
`studiorecon/` derive from the original 3D Gaussian Splatting implementation by
Inria and MPII. Those files keep their upstream copyright headers, which refer
to the Gaussian-Splatting License; a copy is vendored at
`licenses/GAUSSIAN-SPLATTING-LICENSE.md`. That license permits research and
evaluation use only, and it therefore constrains how this repository as a whole
may be used and redistributed.

The SMPL body model is licensed separately by its owner and is not included
here; see `docs/CHECKPOINTS.md`.

## Datasets

EgoHumans, Harmony4D, Mobile Stage, and SelfCap are each obtained from their own
owners under their own terms. No dataset content is redistributed by this
repository; see `docs/DATASETS.md`.

## Intentionally Excluded From First Release

```text
ObjectClear
Depth-Anything-3
Grounded-Segment-Anything / GroundingDINO
EasyMocap
LHM applications
Ditto experiments
WAFT optical flow
old Stable Diffusion/custom diffusion guidance
```

These were development experiments or application-side extensions, not required
for the paper reproduction path.
