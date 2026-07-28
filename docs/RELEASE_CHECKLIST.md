# Release Checklist

Use this checklist before publishing StudioRecon or tagging a release.

## Static Checks

```bash
python -m compileall -q studiorecon
python -m unittest discover -s tests -p 'test_*.py'
bash scripts/smoke_test.sh
```

## Setup

```bash
bash scripts/bootstrap_third_party.sh
```

For a real scene config, verify the required input videos, third-party
submodules, and checkpoints listed in `docs/CHECKPOINTS.md` exist before
launching the full pipeline.

Review `docs/ARCHITECTURE.md` when adding or moving modules. New orchestration
belongs in `studiorecon.pipeline`, not in implementation packages.

## Pipeline Contract

```bash
bash scripts/run_pipeline.sh --config configs/scenes/example.yaml --dry-run
```

The dry run must print the six execution phases:

- `[sparse-to-dense-view-synthesis:all]`
- `[multi-view-human-pose-estimation]`
- `[multi-view-smpl-fitting]`
- `[smpl-mask-refinement]`
- `[dense-background-initialization]`
- `[decoupled-gaussian-reconstruction]`

## Artifact Contract

After running a scene, these paths should exist:

- `work/<scene>/composite/depths/pi3/`
- `work/<scene>/composite/point_clouds/background.ply`
- `work/<scene>/composite/gen3c_input.npz`
- `work/<scene>/pose/merged_result.pkl`
- `outputs/<scene>/humans/associated_result.pkl`
- `outputs/<scene>/<experiment>_background/iteration_*/checkpoint.pth`
- `outputs/<scene>/<experiment>_human/render/<trajectory>_<iteration>.mp4` after
  running `scripts/render.sh`, plus `..._enhanced.mp4` unless `--no-enhance`
- `outputs/<scene>/<experiment>_human/iteration_*/checkpoint.pth`

The pipeline intentionally does not generate these legacy directories; their
presence means an old code path is still reachable: `work/<scene>/easymocap/`,
`composite/inpainted_images/`, `composite/foreground_masks/`,
`composite/colmap_masks/`, `composite/depths/full/`,
`composite/depths/background/`, and `composite/depths/original_aligned/`.

## Runtime Validation

The static smoke test does not download model checkpoints or run GPU-heavy
third-party models. Before tagging a release, run at least one complete scene
and inspect the rendered video.

Reusing an `--experiment` name across runs keeps whichever iteration
directories the new run does not overwrite, so a shorter rerun leaves higher
iterations from the previous one in place. Training warns about this; pass
`--clear-stale-iterations`, or give each run its own experiment name, otherwise
loading "the latest iteration" can combine two different runs.
