#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import sys
import glob
import json
import pickle
from pathlib import Path
from typing import NamedTuple, Optional
from plyfile import PlyData, PlyElement


import cv2
import pandas
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

from studiorecon.gaussian.scene.gaussian_model import BasicPointCloud, GaussianModel
from studiorecon.data.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from studiorecon.utils.system_utils import searchForMaxIteration
from studiorecon.utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
from studiorecon.utils.sh_utils import SH2RGB


def upsample_smpl_canonical(xyz, rgb, normals, subdivisions=1):
    """Upsample SMPL canonical mesh via Loop subdivision.
    
    This increases the number of vertices for denser Gaussian initialization.
    SMPL face topology is identical across all genders (13776 faces, 6890 vertices).
    
    Args:
        xyz: Canonical vertices [N, 3], typically 6890 vertices from SMPL
        rgb: Vertex colors [N, 3]
        normals: Vertex normals [N, 3]
        subdivisions: Number of subdivision iterations
                     0 = disabled (6890 verts)
                     1 = ~27,560 vertices
                     2 = ~110,240 vertices
    
    Returns:
        xyz_upsampled: Upsampled vertices [M, 3] where M > N
        rgb_upsampled: Colors for upsampled vertices [M, 3]
        normals_upsampled: Normals for upsampled vertices [M, 3]
    """
    if subdivisions == 0:
        return xyz, rgb, normals
    
    import trimesh
    from pytorch3d.ops import SubdivideMeshes
    from studiorecon.human.smpl.smpl.body_models import SMPL
    
    # Load SMPL face topology (same for all genders)
    # Face connectivity is identical across male/female/neutral models
    smpl_model_path = os.environ.get("STUDIORECON_SMPL_MODEL", "checkpoints/smpl")
    smpl_model = SMPL(
        model_path=smpl_model_path,
        gender='neutral',
        batch_size=1
    )
    smpl_faces = smpl_model.faces.astype(np.int64)
    
    from pytorch3d.structures import Meshes
    
    # Subdivide mesh using PyTorch3D Loop subdivision
    subdivider = SubdivideMeshes()
    
    # Create Meshes object
    # Meshes expects list of verts and list of faces
    verts_list = [torch.from_numpy(xyz).float()]
    faces_list = [torch.from_numpy(smpl_faces).long()]
    meshes = Meshes(verts=verts_list, faces=faces_list)
    
    for _ in range(subdivisions):
        meshes = subdivider(meshes)
    
    xyz_upsampled = meshes.verts_packed().cpu().numpy()
    faces_upsampled = meshes.faces_packed().cpu().numpy()
    
    # Recompute normals for upsampled mesh
    mesh = trimesh.Trimesh(vertices=xyz_upsampled, faces=faces_upsampled)
    normals_upsampled = mesh.vertex_normals
    
    # Assign gray color to all vertices to match the SMPL fitting initializer.
    rgb_upsampled = np.ones_like(xyz_upsampled, dtype=np.uint8) * 128
    
    return xyz_upsampled, rgb_upsampled, normals_upsampled


class CameraInfo(NamedTuple):
    uid: int
    fname: str
    R: np.array
    T: np.array
    FoVx: np.array
    FoVy: np.array
    image: np.array
    image_path: str
    mask: Optional[np.array] 
    mask_path: Optional[str] 
    fmask: Optional[np.array] 
    fmask_path: Optional[str] 
    depth: Optional[np.array]
    depth_path: Optional[str]
    width: int
    height: int
    cx: float
    cy: float
    smpl_param: Optional[np.array]
    bbox: Optional[list]
    occlusion_mask: Optional[np.array] = None
    occlusion_mask_path: Optional[str] = None

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str

def getNerfppNorm(cam_info, radius_threshold=50):
    def get_center_and_diag(cam_centers):
        filtered_cc = [cam_center for cam_center in cam_centers if np.max(np.abs(cam_center))>=radius_threshold]
        print(f"filtered out {len(filtered_cc)} cameras")
        cam_centers = [cam_center for cam_center in cam_centers if np.max(np.abs(cam_center))<radius_threshold] # filtering
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    # single camera case
    if radius < 1e-3: 
        radius = 1
    print(f"scene radius: {radius}") # radius determine the "scene scale" -> important when densify / pruning

    translate = -center

    return {"translate": translate, "radius": radius}

def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder, masks_folder=None, depths_folder=None):
    img_dict = dict()
    img_files = Path(images_folder).glob("*.png")
    for img_file in img_files:
        img_dict[img_file.name.split(".")[0]] = str(img_file) # fname
    
    cc_dict = dict()
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()
        
        # get camera info
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width
        
        cx = 0. # width / 2
        cy = 0. # height / 2

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FoVy = focal2fov(focal_length_x, height)
            FoVx = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FoVy = focal2fov(focal_length_y, height)
            FoVx = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]

        if not os.path.exists(image_path):
            fname = str(image_name)
            image_path = img_dict[fname]
        else:
            fname = str(image_name)
        image = Image.open(image_path)

        if masks_folder is not None:
            mask_path = Path(masks_folder) / f"{fname}.png.png" # colmap has .png.png format
            if mask_path.exists():
                mask = Image.open(mask_path)
            else:
                mask = None
                mask_path = None
        else:
            mask = None
            mask_path = None

        if depths_folder is not None:
            depth_path = Path(depths_folder) / f"{fname}_aligned.npy"
            if depth_path.exists():
                depth = np.load(depth_path)
            else:
                depth_path = None
                depth = None
        else:
            depth_path = None
            depth = None

        cam_info = CameraInfo(uid=uid, fname=fname, R=R, T=T, FoVy=FoVy, FoVx=FoVx, 
                            image_path=image_path, image=image, mask_path=mask_path, mask=mask, 
                            fmask_path=None, fmask=None, depth_path=depth_path, depth=depth, 
                            width=width, height=height, cx=cx, cy=cy, smpl_param=None, bbox=None)
        cam_infos.append(cam_info)

        # calculate cam_center
        c2w = np.eye(4)
        c2w[:3,:3] = R.T
        c2w[:3,3] = T
        w2c = np.linalg.inv(c2w)
        cc = w2c[:3, 3]

        cc_dict[key] = cc

    sys.stdout.write('\n')
    return cam_infos, cc_dict

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb, normals=None):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    if normals is None:
        normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))
    
    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def _complete_fused_background_ply(point_cloud_dir: Path) -> Optional[Path]:
    fused_path = point_cloud_dir / "background_fused.ply"
    manifest_path = point_cloud_dir / "background_fused_manifest.json"
    if not fused_path.exists() or not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if manifest.get("complete") is True:
        return fused_path
    return None


def _read_gt_input_cameras(source_path: str, uid_offset: int = 0) -> list[CameraInfo]:
    """Load the real input views used to generate GEN3C supervision.

    The release pipeline stores the input-view camera model in the Pi3/COLMAP
    output at composite/undistorted/sparse/0. We add only the t=0 frames and
    prefix their names with ``gt_`` so their human masks can be addressed
    separately from generated GEN3C frames.
    """
    composite_dir = Path(source_path) / "composite"
    images_dir = composite_dir / "images"
    sparse_dir = composite_dir / "undistorted" / "sparse" / "0"

    if not images_dir.exists() or not sparse_dir.exists():
        return []

    images_by_stem = {
        image_path.stem: image_path
        for image_path in sorted(
            list(images_dir.glob("*.png"))
            + list(images_dir.glob("*.jpg"))
            + list(images_dir.glob("*.jpeg"))
        )
    }
    if not images_by_stem:
        return []

    binary_extrinsics = sparse_dir / "images.bin"
    binary_intrinsics = sparse_dir / "cameras.bin"
    text_extrinsics = sparse_dir / "images.txt"
    text_intrinsics = sparse_dir / "cameras.txt"
    try:
        if binary_extrinsics.exists() and binary_intrinsics.exists():
            cam_extrinsics = read_extrinsics_binary(str(binary_extrinsics))
            cam_intrinsics = read_intrinsics_binary(str(binary_intrinsics))
        elif text_extrinsics.exists() and text_intrinsics.exists():
            cam_extrinsics = read_extrinsics_text(str(text_extrinsics))
            cam_intrinsics = read_intrinsics_text(str(text_intrinsics))
        else:
            return []
    except Exception as exc:
        print(f"[WARNING] Failed to read GT input COLMAP cameras from {sparse_dir}: {exc}")
        return []

    gt_cameras = []
    for key in sorted(cam_extrinsics, key=lambda k: cam_extrinsics[k].name):
        extr = cam_extrinsics[key]
        fname = Path(extr.name).stem
        if not fname.endswith("_00000"):
            continue

        image_path = images_by_stem.get(fname)
        if image_path is None:
            print(f"[WARNING] GT input image not found for COLMAP camera {fname}, skipping")
            continue

        intr = cam_intrinsics[extr.camera_id]
        width = intr.width
        height = intr.height
        params = intr.params
        if intr.model == "SIMPLE_PINHOLE":
            focal_length_x = focal_length_y = params[0]
            px, py = params[1], params[2]
        elif intr.model == "PINHOLE":
            focal_length_x, focal_length_y = params[0], params[1]
            px, py = params[2], params[3]
        else:
            print(f"[WARNING] Unsupported GT input camera model {intr.model} for {fname}, skipping")
            continue

        image = Image.open(str(image_path))
        FoVx = focal2fov(focal_length_x, width)
        FoVy = focal2fov(focal_length_y, height)
        cx = (px / (width / 2.0)) - 1.0
        cy = (py / (height / 2.0)) - 1.0

        gt_cameras.append(CameraInfo(
            uid=uid_offset + len(gt_cameras),
            fname=f"gt_{fname}",
            R=np.transpose(qvec2rotmat(extr.qvec)),
            T=np.array(extr.tvec),
            FoVy=FoVy,
            FoVx=FoVx,
            image_path=str(image_path),
            image=image,
            mask_path=None,
            mask=None,
            fmask_path=None,
            fmask=None,
            depth_path=None,
            depth=None,
            width=width,
            height=height,
            cx=cx,
            cy=cy,
            smpl_param=None,
            bbox=None,
        ))

    return gt_cameras

def readColmapSceneInfo(path, images, eval, llffhold=8):
    '''
    - from colmap_loader.py
    - read scene info from colmap data
    '''
    try:
        cameras_extrinsic_file = os.path.join(path, "undistorted/sparse", "0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "undistorted/sparse", "0","cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "undistorted/sparse", "0","images.txt")
        cameras_intrinsic_file = os.path.join(path, "undistorted/sparse", "0","cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    cam_infos_unsorted, cc_dict = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, 
                                                    images_folder=os.path.join(path, reading_dir), 
                                                    masks_folder=os.path.join(path, "colmap_masks"),
                                                    depths_folder=os.path.join(path, "depths", "inpainted_aligned")
                                                    )
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.fname)

    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0] # 80%
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0] # 20%
    else:
        train_cam_infos = cam_infos # 100%
        test_cam_infos = [] # 0%

    nerf_normalization = getNerfppNorm(train_cam_infos) # translate, radius

    ply_path = os.path.join(path, "undistorted/sparse/0/points3D.ply")
    bin_path = os.path.join(path, "undistorted/sparse/0/points3D.bin")
    txt_path = os.path.join(path, "undistorted/sparse/0/points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _, normal = read_points3D_text(txt_path, cc_dict=cc_dict, get_normal=True)
        except:
            xyz, rgb, _ = read_points3D_binary(bin_path)
            normal = None
        storePly(ply_path, xyz, rgb, normals=normal)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readCompositeSceneInfo(
        source_path, model_path, eval, 
        llffhold=8, 
        train_sample_interval: int=-1
        ):
    # load frames, human masks, and aligned depths
    img_dir = os.path.join(source_path, 'composite', 'images')
    mask_dir = os.path.join(source_path, 'composite', 'human_masks')
    depth_dir = os.path.join(source_path, 'composite', 'depths', "aligned")

    img_dict = dict()
    mask_dict = dict()
    depth_dict = dict()
    assert os.path.exists(img_dir)
    for img_fname in (list(Path(img_dir).glob("*.png")) + list(Path(img_dir).glob("*.jpg"))):
        fname = str(os.path.basename(img_fname).split(".")[0])
        img_dict[fname] = str(img_fname)
    if not (mask_dir is None):
        for mask_fname in (list(Path(mask_dir).glob("*.png")) + list(Path(mask_dir).glob("*.jpg"))):
            fname = str(mask_fname.name.split(".")[0])
            mask_dict[fname] = str(mask_fname)
    if not (depth_dir is None):
        for depth_fname in (list(Path(depth_dir).glob("*.npy"))):
            fname = str(depth_fname.name.split("_aligned")[0])
            depth_dict[fname] = str(depth_fname)

    # Load cameras from fitted human outputs.
    humans_path = Path(model_path) / 'humans'
    if (humans_path / 'cameras.pkl').exists():
        cam_file_path = str(humans_path / 'cameras.pkl')
    else:
        first_pnum = sorted(os.listdir(humans_path))[0] # 001
        print(f"[INFO] Using human {first_pnum} pickle file to load cameras.")
        cam_file_path = str(humans_path / first_pnum / 'optimized.pkl')

    # read camera datas
    try:
        cam_data = pandas.read_pickle(cam_file_path)
    except Exception:
        # pandas.read_pickle can reject payloads that plain pickle reads fine.
        with open(cam_file_path, 'rb') as f:
            cam_data = pickle.load(f)

    cam_infos_unsorted = []
    for uid, fname in enumerate(sorted(list(cam_data.keys()))):
        # sample frames per train_sample_interval
        if uid % train_sample_interval != 0:
            continue
        
        cam_dict = cam_data[fname]['camera']
        
        # load image
        image_path = img_dict[fname]
        image = Image.open(image_path)
        
        # get camera parameters
        R = np.transpose(cam_dict['rotation'])
        T = cam_dict['translation'].reshape(-1)
        focal_length_x = cam_dict['intrinsic'][0,0]
        focal_length_y = cam_dict['intrinsic'][1,1]
        if 'width' in cam_dict:
            width = cam_dict['width']
            height = cam_dict['height']
        else:
            width = image.size[0]
            height = image.size[1]
        FoVx = focal2fov(focal_length_x, width)
        FoVy = focal2fov(focal_length_y, height)
        cx = (cam_dict['intrinsic'][0,2] / (width / 2)) - 1.
        cy = (cam_dict['intrinsic'][1,2] / (height / 2)) - 1.
        
        if len(mask_dict) > 0 and fname in mask_dict:
            mask_path = mask_dict[fname] 
            mask = Image.open(mask_path)
        else:
            mask_path = None
            mask = None

        if len(depth_dict) > 0 and fname in depth_dict:
            depth_path = depth_dict[fname]
            depth = np.load(depth_path)
        else:
            depth_path = None
            depth = None

        cam_info = CameraInfo(uid=uid, fname=fname, R=R, T=T, FoVy=FoVy, FoVx=FoVx, 
                            image_path=image_path, image=image, mask_path=mask_path, mask=mask, 
                            fmask_path=None, fmask=None, depth_path=depth_path, depth=depth, 
                            width=width, height=height, cx=cx, cy=cy, smpl_param=None, bbox=None)
        cam_infos_unsorted.append(cam_info)
        
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.fname)

    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0] # 80%
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0] # 20%
    else:
        train_cam_infos = cam_infos # 100%
        test_cam_infos = [] # 0%
    
    nerf_normalization = getNerfppNorm(train_cam_infos)

    scene_info = SceneInfo(point_cloud=None,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=None)

    return scene_info

def readGEN3CSceneInfo(
        source_path, model_path, eval,
        llffhold=8,
        ):
    """
    Read GEN3C generated views for background training.

    Args:
        source_path: Base path containing composite/
        model_path: Model path (not used for GEN3C, but kept for API consistency)
        eval: Whether to split train/test
        llffhold: Test frame interval

    Returns:
        SceneInfo with GEN3C cameras and images

    Directory structure expected:
        source_path/composite/gen3c_output/
            |-- images/gen3c_0000.png ... gen3c_0483.png  (or videos)
            `-- cameras.json
    """
    gen3c_dir = Path(source_path) / 'composite' / 'gen3c_output'
    images_dir = gen3c_dir / 'images'
    refined_images_dir = gen3c_dir / 'images_refined'
    refinement_manifest_path = gen3c_dir / 'refinement_manifest.json'
    cameras_json_path = gen3c_dir / 'cameras.json'

    if not gen3c_dir.exists():
        raise FileNotFoundError(
            f"GEN3C output not found: {gen3c_dir}\n"
            f"Run: python -m preprocess.gen3c_generation --composite_path {Path(source_path) / 'composite'}"
        )

    if not cameras_json_path.exists():
        raise FileNotFoundError(f"GEN3C cameras.json not found: {cameras_json_path}")

    if refined_images_dir.exists() and refinement_manifest_path.exists():
        try:
            refinement_manifest = json.loads(refinement_manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            refinement_manifest = {}
        if refinement_manifest.get("complete") is True:
            images_dir = refined_images_dir
            print(f"[INFO] Loading refined GEN3C views from: {images_dir}")
        else:
            print(f"[WARNING] Ignoring incomplete GEN3C refinement manifest: {refinement_manifest_path}")
            print(f"[INFO] Loading GEN3C views from: {gen3c_dir}")
    else:
        print(f"[INFO] Loading GEN3C views from: {gen3c_dir}")

    # Load cameras
    with open(cameras_json_path, 'r') as f:
        cameras_data = json.load(f)

    # Load images
    img_dict = {}
    if images_dir.exists():
        for img_fname in (list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpg"))):
            fname = str(img_fname.stem)  # e.g., "gen3c_0000"
            img_dict[fname] = str(img_fname)
    else:
        # If images/ doesn't exist, look for videos (may need frame extraction)
        video_files = list(gen3c_dir.glob("*.mp4"))
        if len(video_files) > 0:
            raise NotImplementedError(
                f"Found video files in {gen3c_dir}. Please extract frames to images/ directory first."
            )
        else:
            raise FileNotFoundError(f"No images found in {gen3c_dir}")

    print(f"[INFO] Found {len(img_dict)} GEN3C images")
    print(f"[INFO] Found {len(cameras_data)} camera parameters")

    # Create CameraInfo objects
    cam_infos_unsorted = []
    for uid, (fname, cam_dict) in enumerate(sorted(cameras_data.items())):
        if fname not in img_dict:
            print(f"[WARNING] Image not found for camera {fname}, skipping")
            continue

        # Load image
        image_path = img_dict[fname]
        image = Image.open(image_path)

        # Get camera parameters from cameras.json
        # cameras.json stores c2w (camera-to-world)
        # getWorld2View2 expects R=c2w_rotation, t=w2c_translation (mixed convention!)
        c2w_R = np.array(cam_dict['rotation'], dtype=np.float32)
        c2w_T = np.array(cam_dict['translation'], dtype=np.float32).reshape(-1)

        # Prepare for getWorld2View2's mixed convention:
        # getWorld2View2 does: Rt[:3,:3] = R.transpose(), so R should be c2w rotation
        # getWorld2View2 does: Rt[:3,3] = t, so t should be w2c translation
        R = c2w_R  # Pass c2w rotation (getWorld2View2 will transpose it)
        T = -c2w_R.T @ c2w_T  # Compute w2c translation
        K = np.array(cam_dict['intrinsic'], dtype=np.float32)

        focal_length_x = K[0, 0]
        focal_length_y = K[1, 1]
        width = cam_dict.get('width', image.size[0])
        height = cam_dict.get('height', image.size[1])

        FoVx = focal2fov(focal_length_x, width)
        FoVy = focal2fov(focal_length_y, height)
        cx = (K[0, 2] / (width / 2)) - 1.
        cy = (K[1, 2] / (height / 2)) - 1.

        # GEN3C views don't have masks/depths (they're synthetic)
        cam_info = CameraInfo(
            uid=uid, fname=fname, R=R, T=T, FoVy=FoVy, FoVx=FoVx,
            image_path=image_path, image=image,
            mask_path=None, mask=None,
            fmask_path=None, fmask=None,
            depth_path=None, depth=None,
            width=width, height=height, cx=cx, cy=cy,
            smpl_param=None, bbox=None
        )
        cam_infos_unsorted.append(cam_info)

    cam_infos = sorted(cam_infos_unsorted, key=lambda x: x.fname)

    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    gt_input_cameras = _read_gt_input_cameras(source_path, uid_offset=len(train_cam_infos))
    if gt_input_cameras:
        train_cam_infos.extend(gt_input_cameras)
        gt_count = len(gt_input_cameras)
        n_gen3c = sum(1 for cam in train_cam_infos if cam.fname.startswith("gen3c_"))
        gt_repeats = max(1, int(0.3 * n_gen3c / (0.7 * gt_count)))

        for _ in range(gt_repeats - 1):
            for gt_cam in gt_input_cameras:
                train_cam_infos.append(gt_cam._replace(uid=len(train_cam_infos)))

        print(
            f"[INFO] Added {gt_count} real GT input views from COLMAP, "
            f"oversampled {gt_repeats}x ({gt_count * gt_repeats} total entries)"
        )
    else:
        print("[WARNING] No real GT input views loaded for GEN3C background training")

    nerf_normalization = getNerfppNorm(train_cam_infos)

    print(f"[INFO] GEN3C scene loaded: {len(train_cam_infos)} train, {len(test_cam_infos)} test")

    # Load background point cloud for Gaussian initialization. Prefer the
    # optional GEN3C-fused initializer only when its manifest marks it complete.
    point_cloud_dir = Path(source_path) / 'composite' / 'point_clouds'
    background_ply_path = _complete_fused_background_ply(point_cloud_dir)
    if background_ply_path is not None:
        print(f"[INFO] Using GEN3C-fused background point cloud from {background_ply_path}")
    else:
        background_ply_path = point_cloud_dir / 'background.ply'
    if background_ply_path.exists():
        print(f"[INFO] Loading background point cloud from {background_ply_path}")
        try:
            pcd = fetchPly(str(background_ply_path))
            ply_path = str(background_ply_path)
        except Exception as e:
            print(f"[WARNING] Failed to load background point cloud: {e}")
            pcd = None
            ply_path = None
    else:
        print(f"[WARNING] Background point cloud not found at {background_ply_path}")
        pcd = None
        ply_path = None

    scene_info = SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path
    )

    return scene_info

def readHumanSceneInfo(
    human_path, 
    eval, 
    scene_fnames=[], 
    person_mask_path: str="",
    args=None
    ):    
    # Load canonical human mesh as a point cloud.
    ply_path = str(human_path.parent / f"canonical.ply")
    txt_path = str(human_path.parent / f"canonical.txt")
    xyz, rgb, _, normal = read_points3D_text(txt_path, get_normal=True)
    
    # Apply SMPL upsampling if configured
    if args is not None and hasattr(args, 'upsample_smpl_subdivisions') and args.upsample_smpl_subdivisions > 0:
        print(f"  [SMPL Upsampling] Subdividing canonical mesh (subdivisions={args.upsample_smpl_subdivisions})...")
        xyz, rgb, normal = upsample_smpl_canonical(
            xyz, rgb, normal,
            subdivisions=args.upsample_smpl_subdivisions
        )
        print(f"  Upsampled SMPL canonical: 6890 -> {len(xyz)} vertices ({args.upsample_smpl_subdivisions} subdivisions)")
    else:
        print(f"  Loaded SMPL canonical: {len(xyz)} vertices (no upsampling)")
    
    storePly(ply_path, xyz, rgb, normals=normal)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None
    
    # load masks if exists
    if person_mask_path != "":
        mask_list = glob.glob(os.path.join(person_mask_path, "*.png"))
        mask_list_jpg = glob.glob(os.path.join(person_mask_path, "*.jpg"))
        mask_list = sorted(list(mask_list)+list(mask_list_jpg))
        mask_dict = dict()
        for mask_fname in mask_list:
            fname = str(os.path.basename(mask_fname).split(".")[0])
            mask_dict[fname] = mask_fname
            


    # load cameras and smpls
    try:
        optimized_data = pandas.read_pickle(human_path)
    except Exception:
        with open(human_path, 'rb') as f:
            optimized_data = pickle.load(f)

    default_image = np.zeros((512, 512, 3))
    cam_infos_unsorted = []
    for uid, fname in enumerate(sorted(list(optimized_data.keys()))):
        if len(scene_fnames) > 0:
            if fname not in scene_fnames:
                print(f"{fname} not in scene_fnames")
                continue
            
        # Load optimized data for one human.
        v = optimized_data[fname]
        cam_dict = v['camera']
        smpl_param = v['smpl_param']

        # get camera parameters
        R = np.transpose(cam_dict['rotation'])
        T = cam_dict['translation'].reshape(-1)
        focal_length_x = cam_dict['intrinsic'][0,0]
        focal_length_y = cam_dict['intrinsic'][1,1]
        if 'width' in cam_dict:
            width = cam_dict['width']
            height = cam_dict['height']
        else:
            width = default_image.shape[1]
            height = default_image.shape[0]
        
        # get bbox
        if v['gt_bbox'] is None or 'gt_bbox' not in v:
            FoVy = focal2fov(focal_length_y, height)
            FoVx = focal2fov(focal_length_x, width)
            cx = (cam_dict['intrinsic'][0,2] / (width / 2)) - 1.
            cy = (cam_dict['intrinsic'][1,2] / (height / 2)) - 1.
            bbox = None
        else:
            bbox_dilation = 1.1

            gt_bbox = v['gt_bbox']
            b_x, b_y, b_w, b_h = gt_bbox
            b_x = int(b_x - b_w * (bbox_dilation-1)/2)
            b_y = int(b_y - b_h * (bbox_dilation-1)/2)
            b_w = int(b_w * bbox_dilation)
            b_h = int(b_h * bbox_dilation)
            

            b_x = 0 if b_x < 0 else b_x
            b_y = 0 if b_y < 0 else b_y
            b_w = width-b_x-1 if b_w + b_x >= width else b_w
            b_h = height-b_y-1 if b_h + b_y >= height else b_h

            new_cx = -(b_x) + v['camera']['intrinsic'][0,2]
            new_cy = -(b_y) + v['camera']['intrinsic'][1,2]

            # change intrinsic
            FoVy = focal2fov(focal_length_y, b_h)
            FoVx = focal2fov(focal_length_x, b_w)
            cx = (new_cx / (b_w / 2)) - 1.
            cy = (new_cy / (b_h / 2)) - 1.
            bbox = [b_x, b_y, b_w, b_h]

            # Finally change height and width
            width = b_w
            height = b_h
     
        # to save memory load dummy image in HumanScene cameras
        dummy_image = np.zeros((16, 16, 3))
        dummy_image = Image.fromarray(cv2.cvtColor(dummy_image.astype(np.uint8), cv2.COLOR_BGR2RGB))

        if person_mask_path != "":
            if fname not in mask_dict:
                mask_path = None
                mask = None
            else:
                mask_path = mask_dict[str(fname)] 
                mask = Image.open(mask_path)
        else:
            mask_path = None
            mask = None
        
        cam_info = CameraInfo(uid=uid, fname=fname, R=R, T=T, FoVy=FoVy, FoVx=FoVx, 
                            image_path=None, image=dummy_image, mask_path=mask_path, mask=mask, 
                            fmask_path=None, fmask=None, depth_path=None, depth=None, 
                            width=width, height=height, cx=cx, cy=cy, smpl_param=smpl_param, bbox=bbox,
                            occlusion_mask=None, occlusion_mask_path=None)
        cam_infos_unsorted.append(cam_info)
        
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.fname)

    if eval:
        train_cam_infos = cam_infos
        test_cam_infos = []
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Composite": readCompositeSceneInfo,
    "GEN3C": readGEN3CSceneInfo,
    "Human": readHumanSceneInfo,
}
