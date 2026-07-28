# Data Layout

Input videos live under:

```text
data/<scene>/video/view_0/
data/<scene>/video/view_1/
data/<scene>/video/view_2/
data/<scene>/video/view_3/
```

Build this layout from a published dataset with
`python -m studiorecon.datasets.prepare` (see `docs/DATASETS.md`).

Only these four training views are required for the core training pipeline.
Held-out evaluation views such as `view_4` through `view_7` are optional and
should be added only when validating or rendering evaluation cameras. They are
not consumed by human masks, pose association, SMPL fitting, or Gaussian
training.

Intermediate artifacts live under:

```text
work/<scene>/masks/
work/<scene>/composite/
work/<scene>/pose/
work/<scene>/smpl_fitting/
```

The sparse-to-dense stage keeps the composite workspace intentionally small:

```text
work/<scene>/composite/
  images/                  # synchronized train frames plus optional eval frame 0
  human_masks/             # SAM3 human masks for train frames
  depths/pi3/              # Pi3 keyframe depths used as metric references
  point_clouds/background.ply
  point_clouds/background_original_compact.ply
  point_clouds/background_gen3c_dense.ply   # optional GEN3C-depth points
  point_clouds/background_fused.ply         # optional Gaussian initializer
  point_clouds/background_fused_manifest.json
  undistorted/sparse/0/    # COLMAP-format Pi3 background cameras/points
  gen3c_output/images/     # raw GEN3C frames
  gen3c_output/images_refined/              # optional refined GEN3C frames
  gen3c_output/refinement_manifest.json
  gen3c_input.npz
  eval_cameras.json        # only when scene.eval_views is configured
```

`background_fused.ply` is consumed only when its manifest is complete; otherwise
Gaussian background training falls back to `background.ply`. The fused
initializer uses a compacted copy of the original Pi3 cloud plus non-overlapping
GEN3C-depth points, so the goal is better coverage rather than more Gaussians.
GEN3C masks and Gaussian background training prefer `gen3c_output/images_refined`
only when `refinement_manifest.json` is complete; otherwise they fall back to
the raw `gen3c_output/images` directory.

The pose stage later writes per-frame MoGe depths aligned to sparse COLMAP depth
under `work/<scene>/composite/depths/aligned/`. The sparse COLMAP references are
generated on demand under `work/<scene>/composite/depths/colmap_sparse/`.
StudioRecon does not generate an EasyMocap export, duplicate inpainted-frame
copies, or empty auxiliary mask directories.

Final outputs live under:

```text
outputs/<scene>/humans/
outputs/<scene>/<experiment>_background/
outputs/<scene>/<experiment>_human/
```

Some generated filenames are load-bearing and must not be renamed casually, for
example `view_0_00001.png`, `merged_result.pkl`, and
`composite/gen3c_output/cameras.json`.
