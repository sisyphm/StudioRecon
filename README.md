<div align="center">

# StudioRecon

### 4D Human-Scene Reconstruction from Low-Overlap Captures

**SIGGRAPH Conference Papers '26**

[Minhyuk Hwang](https://github.com/sisyphm)\* &nbsp;·&nbsp; Sangmin Kim\* &nbsp;·&nbsp; Seunguk Do &nbsp;·&nbsp; Daneul Kim &nbsp;·&nbsp; Jaesik Park

Seoul National University &nbsp;·&nbsp; \*equal contribution

[![arXiv](https://img.shields.io/badge/arXiv-2607.09125-b31b1b)](https://arxiv.org/abs/2607.09125)
[![Project Page](https://img.shields.io/badge/Project-Page-1a73e8)](https://sisyphm.github.io/studiorecon-page/)
[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3799902.3811165-fbbc04)](https://doi.org/10.1145/3799902.3811165)
[![License](https://img.shields.io/badge/License-Non--Commercial-green)](LICENSE.md)

<img src="assets/teaser.png" width="95%">

</div>

Given as few as **four sparse, low-overlap videos**, StudioRecon reconstructs
decoupled Gaussians for the background and each human, renders them from
arbitrary novel viewpoints, and refines the composed output with a recursive
enhancement module.

## How It Works

Backgrounds and humans benefit from different priors, so they are reconstructed
separately. A camera-controlled video diffusion model densifies background
supervision from the sparse inputs, while a parametric body model constrains the
humans; the composed render is then harmonized for temporal consistency.

<div align="center">
<img src="assets/pipeline.png" width="100%">
</div>

| Stage | What happens |
| --- | --- |
| **1. Sparse-to-dense view synthesis** | SAM3 masks, Pi3 cameras/depth, and hundreds of GEN3C novel views with reference-guided refinement |
| **2. Multi-view human pose estimation** | CoMotion, DWPose, per-person SAM masks, and cross-view identity association |
| **3. Multi-view SMPL fitting** | NLF-backed 3D fitting, then bounded mask refinement |
| **4. Decoupled Gaussian reconstruction** | Background Gaussians from generated views, then dynamic human Gaussians |
| **5. Recursive enhancement** | Single-step diffusion with motion-adaptive consistency injection |

Rendering uses the paper's DiFiX enhancement setting by default: timestep 180,
input-injection alpha 0.5, and three-frame temporal input injection.

## Setup

```bash
git clone --recursive https://github.com/sisyphm/StudioRecon.git
cd StudioRecon
bash scripts/bootstrap_third_party.sh
```

Then follow [`docs/INSTALL.md`](docs/INSTALL.md) for the environments and
[`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md) for model weights. Stages run in
separate conda environments because the upstream projects pin incompatible
Torch/CUDA versions.

## Quick Start

Prepare a scene from a published dataset (EgoHumans, Harmony4D, Mobile Stage, or
SelfCap). See `docs/DATASETS.md` for the per-scene camera selections:

```bash
python -m studiorecon.datasets.prepare \
  --scene 001_legoassemble \
  --source /path/to/egohumans/001_legoassemble \
  --output data/eval/001_legoassemble
```

Then run the pipeline:

```bash
bash scripts/run_pipeline.sh --config configs/scenes/example.yaml --gpus 0,1
```

Inspect the planned work without running models:

```bash
bash scripts/run_pipeline.sh --config configs/scenes/example.yaml --dry-run
```

Run one validation stage at a time:

```bash
bash scripts/run_pipeline.sh --config configs/scenes/example.yaml --stage sparse-masks --dry-run
```

The long Gaussian training step can be split for validation:

```bash
bash scripts/run_pipeline.sh --config configs/scenes/example.yaml --stage dense-background-init
bash scripts/run_pipeline.sh --config configs/scenes/example.yaml --stage gaussian-background
bash scripts/run_pipeline.sh --config configs/scenes/example.yaml --stage gaussian-human
```

## Rendering

Render a trained scene along one or more camera trajectories. Enhancement runs
by default; pass `--no-enhance` for the raw Gaussian render.

```bash
bash scripts/render.sh \
  --scene-data data/<scene> \
  --scene-work work/<scene> \
  --scene-output outputs/<scene> \
  --experiment <experiment> \
  --trajectory orbit dolly \
  --conda-root /path/to/conda
```

Rendering runs in the main environment while DiFiX runs in its own (it pins
older diffusers/transformers), so pass `--conda-root` to let the enhancement
step activate the `difix` environment. Without it, enhancement runs in whichever
environment invoked the script.

| Trajectory | Camera motion |
| --- | --- |
| `input` | The captured camera views, for side-by-side comparison. |
| `orbit` | Lateral orbit around the input camera path. |
| `dolly` | Dolly in and out along the camera viewing direction. |
| `static` | Single fixed camera with a slightly widened field of view. |
| `static-orbit` | Orbit around a single fixed viewpoint. |
| `smooth` | Temporally smoothed version of the input camera path. |
| `smooth-orbit` | Smoothed camera path with a small orbit. |

Camera-path amplitudes are expressed relative to the scene radius, so they adapt
to differently scaled scenes; `--trajectory-scale` widens (>1) or tightens (<1)
them if a scene needs more or less movement.

Videos are written to `outputs/<scene>/<experiment>_human/render/`, with
`<trajectory>_<iteration>.mp4` alongside `<trajectory>_<iteration>_enhanced.mp4`.
The latest trained iteration is used unless `--iteration` says otherwise.

## Documentation

| | |
| --- | --- |
| [`docs/INSTALL.md`](docs/INSTALL.md) | Environments, with the version pins each stage needs |
| [`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md) | Model weights and how to obtain them |
| [`docs/DATASETS.md`](docs/DATASETS.md) | Preparing EgoHumans, Harmony4D, Mobile Stage, SelfCap |
| [`docs/DATA_LAYOUT.md`](docs/DATA_LAYOUT.md) | Directory contract for inputs and outputs |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Package boundaries |
| [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md) | Upstream components and licenses |

Ablations, application scripts, and experiment helpers are intentionally not
part of this release.

## Citation

```bibtex
@inproceedings{hwang2026studiorecon,
  title     = {4D Human-Scene Reconstruction from Low-Overlap Captures},
  author    = {Hwang, Minhyuk and Kim, Sangmin and Do, Seunguk and
               Kim, Daneul and Park, Jaesik},
  booktitle = {SIGGRAPH Conference Papers '26},
  year      = {2026},
  doi       = {10.1145/3799902.3811165},
  eprint    = {2607.09125},
  archivePrefix = {arXiv},
}
```

## License

Released for non-commercial research and evaluation use; see [`LICENSE.md`](LICENSE.md).
Third-party components, model checkpoints, and datasets keep their own licenses
and are not redistributed here — see `docs/THIRD_PARTY.md`,
`docs/CHECKPOINTS.md`, and `docs/DATASETS.md`.
