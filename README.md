# StudioRecon

Official implementation of **4D Human-Scene Reconstruction from Low-Overlap
Captures** (SIGGRAPH Conference Papers '26).

Minhyuk Hwang\*, Sangmin Kim\*, Seunguk Do, Daneul Kim, Jaesik Park
&nbsp;·&nbsp; Seoul National University &nbsp;·&nbsp; \*equal contribution

[Project page](https://sisyphm.github.io/studiorecon-page/)
&nbsp;·&nbsp; [DOI](https://doi.org/10.1145/3799902.3811165)

StudioRecon reconstructs 4D human scenes from sparse, low-overlap cameras by
decoupling background and humans: background supervision is densified with a
camera-controlled video diffusion model, deformable Gaussian humans are
initialized from cross-view identity association and triangulated multi-view
keypoint fitting, and a recursive enhancement module harmonizes the composed
output.

Public usage is shell-script first; the scripts call small Python CLI modules
under `studiorecon`.

## Core Batch Pipeline

1. Sparse-to-dense view synthesis: human masks, Pi3 cameras/depth, GEN3C views, and reference-guided GEN3C refinement.
2. Multi-view human pose estimation: CoMotion, DWPose, SAM masks, and identity association.
3. Multi-view SMPL fitting: NLF-backed fitting with Pi3 scale handling.
4. SMPL mask refinement: bounded pose/shape correction plus conservative visible-mask support.
5. Dense background initialization: GEN3C-depth point fusion into the background initializer.
6. Decoupled Gaussian reconstruction: densified background Gaussians with refined generated-view supervision plus real input-view supervision, followed by dynamic human Gaussians.
7. Trajectory rendering and enhancement: render the trained scene along a camera trajectory, then refine it with DiFiX against the raw training-view frames (see [Rendering](#rendering)).

Rendering uses the paper's DiFiX enhancement setting by default: timestep 180,
input-injection alpha 0.5, and three-frame temporal input injection.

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

See `docs/ARCHITECTURE.md` for package boundaries, `docs/DATASETS.md` for scene
preparation, and `docs/CHECKPOINTS.md` for model weights.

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
}
```

## License

Released for non-commercial research and evaluation use; see `LICENSE.md`.
Third-party components, model checkpoints, and datasets keep their own licenses
and are not redistributed here — see `docs/THIRD_PARTY.md`,
`docs/CHECKPOINTS.md`, and `docs/DATASETS.md`.
