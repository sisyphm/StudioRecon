# Architecture

StudioRecon is organized around the paper pipeline, with orchestration separated
from numerical implementations.

## Package Boundaries

| Package | Responsibility |
| --- | --- |
| `studiorecon.cli` | Thin command-line entrypoint and execution-plan formatting. |
| `studiorecon.pipeline` | Paper-phase orchestration and subprocess command construction. |
| `studiorecon.config` | YAML schema, path resolution, and validation. |
| `studiorecon.datasets` | Raw-dataset ingestion into the `data/<scene>` input layout. |
| `studiorecon.preprocessing` | Sparse-to-dense view synthesis and per-view pose-estimation commands. |
| `studiorecon.human` | SMPL, NLF wrapping, identity association, and multi-view SMPL fitting. |
| `studiorecon.data` | Loaders that adapt saved artifacts into Gaussian/human training objects. |
| `studiorecon.gaussian` | Gaussian scene representation, rendering, deformation, and optimization. |
| `studiorecon.rendering` | Trajectory rendering from trained checkpoints, with optional enhancement. |
| `studiorecon.enhancement` | Final DiFiX rendered-video enhancement and its internal DiFiX engine. |
| `studiorecon.geometry` | Small reusable geometry routines. |
| `studiorecon.utils` | Shared low-level utilities inherited from the research stack. |
| `scripts` | Thin shell/Python entrypoints, third-party bootstrap, and smoke tests. |

## Current Assessment

The release structure is now readable enough for paper reproduction: public
commands map to the paper phases, external systems are isolated behind
subprocess boundaries, and default-flow modules use release-facing terminology.

The code is still not a small library. Several numerical modules remain large
because they preserve reproduction-sensitive optimizer behavior:

| Module | Why it is still large |
| --- | --- |
| `human/pose_estimation/multiview_smpl_fitter.py` | NLF/SMPL fitting, filtering, temporal repair, and diagnostics are tightly coupled. |
| `human/pose_estimation/smpl_fitting.py` | Bridges saved multi-view pose artifacts to the fitter and renderer. |
| `gaussian/training/train_humans.py` | Contains the active background/human optimizer loop and checkpoint contract. |
| `gaussian/rendering/renderer_wrapper.py` | Rendering, logging, and video export helpers share optimizer state assumptions. |
| `enhancement/recursive.py` | Internal DiFiX engine used by the compact release-facing final enhancement wrapper. |

## Refactor Rules

- Keep `studiorecon.pipeline` as the only place that sequences paper phases.
- Keep implementation modules importable without third-party GPU packages when
  possible; heavy dependencies should stay inside command entrypoints/functions.
- Do not move artifact filenames casually. Some names are historical because
  downstream loaders and checkpoint compatibility depend on them.
- Prefer small new adapters around large optimizer modules over broad rewrites
  that risk changing numerical behavior.
