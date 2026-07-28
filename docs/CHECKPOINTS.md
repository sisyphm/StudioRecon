# Checkpoints And Model Weights

StudioRecon does not commit model weights. Download them from the upstream
owners, place them at the paths below, or override the paths in a scene YAML.

## Required Local Files

| Component | Used by | Expected path | How to acquire |
| --- | --- | --- | --- |
| NLF v0.3.2 TorchScript | Multi-view SMPL fitting | `checkpoints/nlf_l_multi_0.3.2.torchscript` | Download `nlf_l_multi_0.3.2.torchscript` from the official NLF v0.3.2 GitHub release using the commands below. |
| SMPL neutral model | CoMotion pose post-processing, NLF/SMPL fitting, and Gaussian human deformation | `checkpoints/smpl/SMPL_NEUTRAL.pkl` | Download SMPL v1.1.0 from the official SMPL website and place/rename the neutral model to this path. |
| Segment Anything ViT-H | Per-person masks after pose association | `checkpoints/sam/sam_vit_h_4b8939.pth` | Download from Meta Segment Anything using the commands below. |
| GEN3C + Cosmos checkpoints | Dense generated views | `third_party/GEN3C/checkpoints/` | Follow the upstream GEN3C README checkpoint setup, summarized below. |

Expected GEN3C files include:

```text
third_party/GEN3C/checkpoints/Gen3C-Cosmos-7B/model.pt
third_party/GEN3C/checkpoints/Cosmos-Tokenize1-CV8x8x8-720p/model.pt
third_party/GEN3C/checkpoints/Cosmos-Tokenize1-CV8x8x8-720p/mean_std.pt
third_party/GEN3C/checkpoints/Cosmos-Tokenize1-CV8x8x8-720p/image_mean_std.pt
third_party/GEN3C/checkpoints/google-t5/t5-11b/
```

GEN3C checkpoint acquisition is handled by the upstream GEN3C script. From an
activated `cosmos-predict1` environment:

```bash
cd third_party/GEN3C
huggingface-cli login
CUDA_HOME="$CONDA_PREFIX" PYTHONPATH="$(pwd)" \
  python scripts/download_gen3c_checkpoints.py --checkpoint_dir checkpoints
```

The downloader fetches `nvidia/Gen3C-Cosmos-7B`,
`nvidia/Cosmos-Tokenize1-CV8x8x8-720p`, and `google-t5/t5-11b`, and verifies
the files listed in the downloader script's checksum table. Do not manually
rename these directories; StudioRecon passes `third_party/GEN3C/checkpoints/`
directly to GEN3C.

Budget roughly **110 GB** for this step, and expect it to take a while. The
bulk is `google-t5/t5-11b`, which the downloader fetches in both PyTorch and
TensorFlow formats. Only the PyTorch weights are loaded, so
`google-t5/t5-11b/tf_model.h5` can be deleted afterwards to reclaim about
42 GB.

## NLF TorchScript

The SMPL fitting stage requires the official NLF-L multi-person TorchScript
checkpoint from the upstream NLF v0.3.2 release:

```bash
mkdir -p checkpoints
curl -L \
  https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.torchscript \
  -o checkpoints/nlf_l_multi_0.3.2.torchscript
```

Verify the file before running SMPL fitting:

```bash
sha256sum checkpoints/nlf_l_multi_0.3.2.torchscript
```

The checkpoint used for local validation has SHA256:

```text
52bee28edb6ea9148691331df87cfc238d7e3d9134dc60104a5aaed282a9ddad
```

## Runtime-Downloaded Or Optional Local Mirrors

| Component | Used by | Default behavior | Optional local setup |
| --- | --- | --- | --- |
| SAM3 | Text-prompt human/background masks | `build_sam3_image_model()` downloads from the gated Hugging Face `facebook/sam3` repo when authenticated. | If you mirror the SAM3 checkpoint locally, set `checkpoints.sam3: checkpoints/sam3/sam3.pt` in the scene YAML. |
| Pi3 | Sparse-view camera/depth reconstruction | The Pi3 code downloads/loads `yyfz233/Pi3` through the upstream package cache. | Mirror the Hugging Face artifacts in the environment cache for offline runs. |
| DWPose | 2D body/hand/face detections | `controlnet_aux` downloads `wanghaofan/dw-ll_ucoco_384` as needed. | Pre-populate the Hugging Face cache in the `studiorecon` environment. |
| DiFiX | GEN3C refinement and final rendered-video enhancement | Uses `nvidia/difix_ref` by default. | Pre-cache the Hugging Face model in the `difix` environment. |

SAM3 is the only gated model in the pipeline: its Hugging Face repository is
set to manual approval, so requests are reviewed rather than granted
automatically. Request access at `https://huggingface.co/facebook/sam3` **before**
starting, then authenticate:

```bash
hf auth login
```

The other runtime-downloaded models (`yyfz233/Pi3`,
`wanghaofan/dw-ll_ucoco_384`, `nvidia/difix_ref`, and the GEN3C/Cosmos and T5
repositories) are public and need no approval, though `hf auth login` still
helps avoid anonymous rate limits.

## Segment Anything ViT-H

The pose stage uses the original Segment Anything ViT-H checkpoint for
per-person masks after 2D/3D pose association. Download it from Meta's public
checkpoint host into the documented path:

```bash
mkdir -p checkpoints/sam
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth \
  -O checkpoints/sam/sam_vit_h_4b8939.pth
```

The `sam` environment must be able to import the `segment_anything`
package from `third_party/segment-anything`. The scene YAML points to the
checkpoint with:

```yaml
runtime:
  env_sam: sam
checkpoints:
  sam: checkpoints/sam/sam_vit_h_4b8939.pth
```

## SMPL Neutral Model

Download SMPL v1.1.0 from the official SMPL website after accepting its
license, then place the neutral model at the canonical StudioRecon path:

```bash
mkdir -p checkpoints/smpl
cp /path/to/SMPL_NEUTRAL.pkl checkpoints/smpl/SMPL_NEUTRAL.pkl
```

CoMotion expects this same file under its own source tree. StudioRecon creates
a link from `third_party/ml-comotion/src/comotion_demo/data/smpl/SMPL_NEUTRAL.pkl`
to the canonical checkpoint path at runtime, so users should not manually copy
the file into multiple places.

Check that you have v1.1.0 rather than v1.0.0 — the pipeline needs the 300
shape components of v1.1.0:

```bash
python -c "import pickle; d=pickle.load(open('checkpoints/smpl/SMPL_NEUTRAL.pkl','rb'),encoding='latin1'); print(d['shapedirs'].shape)"
# expected: (6890, 3, 300)
```

## Verifying A Fresh Setup

After downloading, this should list every required file:

```bash
ls -l checkpoints/nlf_l_multi_0.3.2.torchscript \
      checkpoints/smpl/SMPL_NEUTRAL.pkl \
      checkpoints/sam/sam_vit_h_4b8939.pth \
      third_party/GEN3C/checkpoints/Gen3C-Cosmos-7B/model.pt \
      third_party/GEN3C/checkpoints/Cosmos-Tokenize1-CV8x8x8-720p/model.pt
```

Approximate download sizes: NLF 470 MB, SAM ViT-H 2.4 GB, SMPL 40 MB,
GEN3C/Cosmos and T5 about 110 GB.

## Notes For Release

Do not commit downloaded weights. The repository `.gitignore` excludes
`checkpoints/`, third-party checkpoint folders, and common model-weight
extensions.

For deterministic paper reproduction, record the exact upstream revisions,
download dates, and checksums used for the released experiments.
