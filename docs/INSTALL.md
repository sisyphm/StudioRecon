# Installation

StudioRecon uses several upstream research projects with conflicting dependency
sets. The public scripts are shell-first, but each paper phase may run in a
different environment.

## 1. Main Environment

Create the main environment and install StudioRecon:

Fetch the third-party sources first (section 2), because the steps below build
extensions from `third_party/`.

```bash
conda create -n studiorecon python=3.10 -y
conda activate studiorecon

# Install torch first: the CUDA extensions below compile against it.
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121

pip install -e .
pip install third_party/segment-anything

# These build CUDA extensions and import torch inside setup.py, so they must
# see the environment's torch rather than pip's isolated build environment.
# PyTorch3D compiles from source and takes a while.
pip install --no-build-isolation \
  "git+https://github.com/facebookresearch/pytorch3d.git@stable"
pip install --no-build-isolation third_party/diff-gaussian-rasterization
pip install --no-build-isolation third_party/simple-knn

# Neither is published on PyPI. MoGe supplies the monocular depth model used by
# depth alignment; chumpy is needed to unpickle the SMPL body model. chumpy's
# setup.py imports pip, so it also needs --no-build-isolation.
pip install git+https://github.com/microsoft/MoGe.git
pip install --no-build-isolation git+https://github.com/mattloper/chumpy

# DWPose calls mmdet/mmpose directly and fails with a bare NameError if they
# are absent, so install the OpenMMLab stack with its own installer.
# setuptools must stay below 81: mmengine imports pkg_resources, which newer
# setuptools removed.
pip install "setuptools<81"
pip install -U openmim
mim install mmengine==0.10.6
mim install mmcv==2.1.0
mim install mmdet==3.2.0
mim install mmpose==1.3.2

# mmpose pulls a prebuilt xtcocotools compiled against numpy 1.x, which raises
# "numpy.dtype size changed" on import. Rebuild it against this environment.
pip install meson-python meson ninja
pip install --force-reinstall --no-binary xtcocotools --no-build-isolation \
  xtcocotools==1.14.3
```

PyTorch3D is required: SMPL skinning queries `pytorch3d.ops.knn_points`, the
SMPL mesh renderer is built on it, and `--upsample-smpl-subdivisions` uses its
mesh subdivision. There are no official wheels for most torch/CUDA
combinations, so it is built from source here.

Pi3 needs no install: the pipeline adds `third_party/Pi3` to `sys.path` via the
`--pi3-root` argument.

`pip install -e .` installs the pure-Python dependencies declared in
`pyproject.toml`, including `pycolmap`, `plyfile`, and `scipy`. `chamfer_distance`
is installed separately because it is not published on PyPI. The Pi3 and MoGe
model code is provided by the Pi3/related third-party checkouts and must be
importable in the `studiorecon` environment before running preprocessing.

Do not install `third_party/Difix3D/requirements.txt` into this environment; it
pins an older diffusers/transformers stack and would replace this environment's
torch. DiFiX has its own environment (section 3).

## 2. Third-Party Source

Fetch source projects:

```bash
bash scripts/bootstrap_third_party.sh
```

Required source projects:

```text
third_party/sam3
third_party/segment-anything
third_party/Pi3
third_party/GEN3C
third_party/ml-comotion
third_party/Difix3D
third_party/diff-gaussian-rasterization
third_party/simple-knn
```

## 3. Separate Environments

Stages run in separate conda environments because the upstream projects pin
incompatible Torch, CUDA, and diffusers versions. These are the versions the
released results were produced with:

| Environment | Stage | Python | Torch |
| --- | --- | --- | --- |
| `studiorecon` | preprocessing, SMPL fitting, Gaussian training | 3.10 | 2.5.1+cu121 |
| `sam3` | SAM3 text-prompt masks | 3.12 | 2.5.1+cu121 |
| `cosmos-predict1` | GEN3C generation | 3.10 | 2.6.0+cu124 |
| `comotion` | CoMotion SMPL tracking | 3.10 | 2.5.1+cu121 |
| `sam` | Segment Anything per-person masks | 3.8 | 2.1.0+cu121 |
| `difix` | DiFiX refinement and enhancement | 3.10 | 2.9.1+cu128 |

Environment names are configurable per scene under `runtime:` in the scene YAML,
so rename them freely as long as the config matches.

Each stage environment installs its upstream project from this repository's
`third_party/` checkout, not from a system copy:

```bash
# SAM3 masks.
# Python 3.12 ships without setuptools, and installing sam3 pulls a newer torch,
# so setuptools/numpy come first and the torch pin is reapplied afterwards.
conda create -n sam3 python=3.12 -y && conda activate sam3
pip install setuptools numpy
pip install -e third_party/sam3
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121

# GEN3C generation — follow third_party/GEN3C/README for its full setup
conda create -n cosmos-predict1 python=3.10 -y && conda activate cosmos-predict1
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.49.0 diffusers==0.32.2 accelerate peft

# CoMotion tracking.
# CoMotion requires PyQt6, whose newest release has no Python 3.10 wheel and
# would be built from source; pin a version that ships one.
conda create -n comotion python=3.10 -y && conda activate comotion
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.48.0
pip install "PyQt6==6.9.1"
pip install -e third_party/ml-comotion

# Segment Anything per-person masks.
# segment-anything declares neither numpy nor torchvision, and the StudioRecon
# module that runs in this environment also needs opencv and tqdm.
conda create -n sam python=3.8 -y && conda activate sam
pip install torch==2.1.0 torchvision==0.16.0 \
  --index-url https://download.pytorch.org/whl/cu121
pip install numpy opencv-python tqdm
pip install -e third_party/segment-anything

# DiFiX refinement.
# diffusers 0.25.1 needs huggingface-hub<0.26, which still provides
# `cached_download`; a newer hub breaks the import.
conda create -n difix python=3.10 -y && conda activate difix
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==4.38.0 diffusers==0.25.1 peft==0.9.0 accelerate \
  huggingface-hub==0.25.1
```

Each block above was verified by building the environment from scratch.

GEN3C additionally requires its own model dependencies; follow the upstream
`third_party/GEN3C` instructions inside the `cosmos-predict1` environment before
running the view-synthesis stage.

Pass `--conda-root` to the pipeline so each stage activates its environment
rather than running in whichever environment invoked the script:

```bash
bash scripts/run_pipeline.sh --config configs/scenes/example.yaml \
  --conda-root /path/to/conda
```

## 4. Checkpoints

See `docs/CHECKPOINTS.md`. Model files are intentionally not committed.

## 5. Smoke Test

After installing the package:

```bash
bash scripts/run_pipeline.sh --config configs/scenes/example.yaml --dry-run
python -m compileall -q studiorecon
bash scripts/smoke_test.sh
```
