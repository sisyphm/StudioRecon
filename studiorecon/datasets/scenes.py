"""Registry of the scenes evaluated in the paper.

The training-camera selection is reproduction-critical: the paper uses four
training cameras spaced roughly 90 degrees apart, and the cameras listed here
are the ones used for the reported results. In every published dataset the
training cameras are the camera directories at the scene root and the held-out
evaluation cameras are the remaining cameras in the dataset's evaluation
directory (`exo/` for the fisheye datasets, `images/` for the pinhole datasets).
Evaluation cameras are assigned to `view_4`, `view_5`, ... in sorted order.

Scene-level settings that the pipeline consumes (human count, experiment name,
iteration counts) live in `configs/scenes/*.yaml`, not here.
"""

from __future__ import annotations

from dataclasses import dataclass


EGOHUMANS = "egohumans"
HARMONY4D = "harmony4d"
MOBILESTAGE = "mobilestage"
SELFCAP = "selfcap"

#: Datasets whose cameras use the OPENCV_FISHEYE model with COLMAP calibration.
FISHEYE_DATASETS = frozenset({EGOHUMANS, HARMONY4D})
#: Datasets whose cameras use the pinhole model with EasyMocap-style `intri.yml`.
PINHOLE_DATASETS = frozenset({MOBILESTAGE, SELFCAP})
DATASETS = tuple(sorted(FISHEYE_DATASETS | PINHOLE_DATASETS))


@dataclass(frozen=True, slots=True)
class SceneSpec:
    """One evaluated scene and the training-camera selection used for it."""

    dataset: str
    training_cams: tuple[str, ...]
    #: Path of the scene directory relative to the dataset download root.
    source_subpath: str


#: Scene name -> specification.
SCENES: dict[str, SceneSpec] = {
    # EgoHumans (360 degree coverage)
    "001_legoassemble": SceneSpec(
        EGOHUMANS, ("cam01", "cam05", "cam06", "cam07"), "001_legoassemble"
    ),
    "001_tennis": SceneSpec(EGOHUMANS, ("cam01", "cam06", "cam13", "cam17"), "001_tennis"),
    "001_fencing": SceneSpec(EGOHUMANS, ("cam01", "cam04", "cam10", "cam14"), "001_fencing"),
    # Harmony4D (360 degree coverage); scenes are nested one level under a group.
    "001_sword": SceneSpec(
        HARMONY4D, ("cam01", "cam06", "cam08", "cam09"), "04_sword_part1/001_sword"
    ),
    "001_grappling": SceneSpec(
        HARMONY4D, ("cam01", "cam03", "cam04", "cam14"), "02_grappling/001_grappling"
    ),
    "005_karate": SceneSpec(HARMONY4D, ("cam01", "cam03", "cam06", "cam13"), "09_karate/005_karate"),
    # Mobile Stage / SelfCap (180 degree coverage, frontal hemisphere only)
    "dance3": SceneSpec(MOBILESTAGE, ("04", "16", "20", "29"), "dance3"),
    # SelfCap keeps calibration in a sibling directory (`yoga-calib`), so this
    # scene needs an explicit --calib-dir.
    "yoga": SceneSpec(SELFCAP, ("00", "06", "16", "22"), "yoga-release"),
}


def get_scene(name: str) -> SceneSpec:
    """Look up a registered scene, raising a helpful error when unknown."""
    try:
        return SCENES[name]
    except KeyError:
        known = ", ".join(sorted(SCENES))
        raise KeyError(f"Unknown scene {name!r}. Registered scenes: {known}") from None
