"""Human-readable paper-phase plan for StudioRecon commands."""

from __future__ import annotations

from studiorecon.pipeline.context import PipelineContext


def format_plan(ctx: PipelineContext, phases: list[str]) -> str:
    cfg = ctx.config
    paths = ctx.paths
    lines = [
        "StudioRecon execution plan",
        f"  scene: {cfg.scene.name}",
        f"  humans: {cfg.scene.num_humans}",
        f"  train views: {','.join(str(v) for v in cfg.scene.train_views)}",
        (
            f"  init frame: {cfg.scene.init_frame} (auto-selected during pose merge)"
            if cfg.scene.init_frame == "auto"
            else f"  init frame: {cfg.scene.init_frame}"
        ),
        (
            f"  reference view: {cfg.scene.reference_view} (auto-selected during pose merge)"
            if cfg.scene.reference_view == "auto"
            else f"  reference view: {cfg.scene.reference_view}"
        ),
        f"  gpus: {cfg.runtime.gpus}",
        f"  data: {paths.scene_data}",
        f"  work: {paths.scene_work}",
        f"  outputs: {paths.scene_output}",
        "  execution phases:",
    ]
    lines.extend(f"    - {phase}" for phase in phases)
    return "\n".join(lines)


PIPELINE_PHASES = [
    "sparse-to-dense view synthesis: human masks, Pi3 cameras/depth, GEN3C views",
    "multi-view human pose estimation: CoMotion/DWPose/SAM and cross-view association",
    "multi-view SMPL fitting: NLF-backed fitting with Pi3 scale handling",
    "SMPL mask refinement: hard-gated pose/shape correction and support masks",
    "dense background initialization: GEN3C-depth point fusion",
    "decoupled Gaussian reconstruction: background Gaussians then dynamic human Gaussians",
]
