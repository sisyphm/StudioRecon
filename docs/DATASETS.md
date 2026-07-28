# Datasets

StudioRecon consumes undistorted, fixed-resolution frames:

```text
data/<scene>/video/view_0 .. view_3   training views
data/<scene>/video/view_4 ...         held-out evaluation views (optional)
```

`studiorecon.datasets.prepare` builds that layout from the published releases of
the four datasets evaluated in the paper. Only the four training views are
required to run the pipeline; evaluation views are optional.

## Obtaining The Raw Data

Each dataset must be downloaded from its own owner under its own license.
StudioRecon does not redistribute any of them.

| Dataset | Scenes used | Notes |
| --- | --- | --- |
| EgoHumans | `001_legoassemble`, `001_tennis`, `001_fencing` | Fisheye, COLMAP calibration. |
| Harmony4D | `001_sword`, `001_grappling`, `005_karate` | Fisheye, COLMAP calibration. Scenes are nested one level under a group directory. |
| Mobile Stage | `dance3` | Pinhole, `optimized/intri.yml`. |
| SelfCap | `yoga` | Pinhole. Calibration lives in a sibling directory, so pass `--calib-dir`. |

## Usage

```bash
# EgoHumans / Harmony4D
python -m studiorecon.datasets.prepare \
  --scene 001_legoassemble \
  --source /path/to/egohumans/001_legoassemble \
  --output data/eval/001_legoassemble

# SelfCap keeps calibration outside the scene directory
python -m studiorecon.datasets.prepare \
  --scene yoga \
  --source /path/to/selfcap/yoga-release \
  --calib-dir /path/to/selfcap/yoga-calib \
  --output data/selfcap/yoga
```

List the registered scenes and their camera selections:

```bash
python -m studiorecon.datasets.prepare --list-scenes
```

Useful options: `--no-eval-views` prepares only `view_0..view_3`,
`--max-frames` changes the 121-frame default, `--training-cams` overrides the
registered camera selection, and `--workers` sets the thread count.

Each run writes `eval_views.txt`, `eval_view_mapping.json`, and
`prepare_summary.json` next to `video/`. The `eval_views` list is what belongs in
the scene YAML's `scene.eval_views`.

## Camera Selection

The paper uses four training cameras spaced roughly 90 degrees apart and
evaluates on held-out cameras at intermediate angles. That selection is
reproduction-critical, so it is pinned per scene in
`studiorecon/datasets/scenes.py`.

In every published dataset the training cameras are the camera directories at
the scene root, and the held-out cameras are the remaining ones in the
dataset's evaluation directory (`exo/` for fisheye datasets, `images/` for
pinhole datasets). Evaluation cameras are assigned to `view_4`, `view_5`, ... in
sorted order.

## Rectification

Frames are undistorted to a pinhole model and resized to 1280x704.

For the fisheye datasets, training views are rectified with
`estimateNewCameraMatrixForUndistortRectify(balance=0.0)`, which retains a wider
field of view (about 0.91x the calibrated focal length) and so gives the
reconstruction more scene context. Evaluation views keep the calibrated
intrinsics with the principal point centered, so held-out renders are compared
against the cameras as calibrated.

For the pinhole datasets, both view groups use
`getOptimalNewCameraMatrix(alpha=0)`, which crops to the valid region so
undistortion leaves no black margins.

## Verification

The ingest is checked by regenerating a scene and comparing every frame against
the corresponding released inputs. `001_legoassemble` (EgoHumans),
`001_grappling` and `001_sword` (Harmony4D), `dance3` (Mobile Stage), and `yoga`
(SelfCap) reproduce byte-identically across all of their views.
