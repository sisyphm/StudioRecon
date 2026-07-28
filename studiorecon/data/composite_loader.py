import os
import json
from pathlib import Path
from typing import List, Union, NamedTuple, Optional, Dict

import torch

from studiorecon.config.gaussian_training import ModelParams, PipelineParams
from studiorecon.gaussian.scene import Scene, GaussianModel, HumanScene
from studiorecon.human.smpl.deformer import SMPLDeformer
from studiorecon.utils.system_utils import searchForMaxIteration



class PersonTrain(NamedTuple):
    uids : Union[List, torch.Tensor]        # for trans_grids
    fnames : Union[List, torch.Tensor]      # to check whether it's a scene requiring human
    model_path: Path
    smpl_local_poses: torch.Tensor
    smpl_global_poses: torch.Tensor
    detected_bbox: List
    beta: torch.Tensor
    smpl_deformer: SMPLDeformer
    gaussians: GaussianModel
    do_trans_grid: bool
    trans_grids: Optional[torch.Tensor]
    grid_optimizer: Optional[torch.optim.Optimizer]
    view_dir_reg: bool
    human_scene: Scene
    person_number: str
    smpl_scale: torch.Tensor
    init_smpl_jnts: torch.Tensor
    cam_centers: torch.Tensor
    cc_smpl_dir: torch.Tensor    
    representative_img: torch.Tensor
    misc: Dict


def _complete_support_mask_dir(human_model_path: Path) -> Path | None:
    support_dir = human_model_path / "support_masks"
    manifest_path = support_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError:
        return None
    if manifest.get("complete") is True:
        return support_dir
    return None


def _complete_refined_smpl_path(human_model_path: Path) -> Path | None:
    refined_path = human_model_path / "optimized_refined.pkl"
    manifest_path = human_model_path / "refined_smpl_manifest.json"
    if not refined_path.exists() or not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError:
        return None
    if manifest.get("complete") is True:
        return refined_path
    return None


def load_composite_data(
    dataset : ModelParams,
    pipe : PipelineParams,
    type: str="train",
    iteration : int=-1,
    exp_name: str="debug",
    human_train_opt = None,
    data_phase: int = 2,
    background_checkpoint: str = None,
    human_dir: str = "humans",
    **kwargs
    ):
    '''
    Load scene Gaussians and processed human information.

    Args:
        data_phase: Internal selector (1 = GEN3C background views, 2 = raw human videos)

    Returns:
        scene: Scene object containing background Gaussians and train cameras.
        people_infos: PersonTrain objects of each human (SMPL parameters)
    '''

    # ------------------------- load scene -------------------------
    scene_gaussians = GaussianModel(dataset.sh_degree)
    print(f"[INFO] Loading scene data (data phase {data_phase})")
    if type == "train":
        scene = Scene(dataset, scene_gaussians, scene_type="human", load_iteration=iteration, view_dir_reg=pipe.view_dir_reg, exp_name=None, data_phase=data_phase)
        # make output path
        scene.model_path = str(os.path.join(str(scene.model_path), exp_name))
        os.makedirs(scene.model_path, exist_ok=True)
    elif type == "test":
        # Don't load iteration during Scene init - we'll search for it after updating model_path
        scene = Scene(dataset, scene_gaussians, scene_type="human", load_iteration=None, view_dir_reg=pipe.view_dir_reg, exp_name=None, data_phase=data_phase)
        scene.model_path = str(os.path.join(str(scene.model_path), exp_name))
        # Honor an explicitly requested iteration. Falling back to the newest one
        # silently mixes humans from a different run with the requested
        # background whenever several iterations are present.
        if iteration is not None and iteration > 0:
            loaded_iter = iteration
        else:
            loaded_iter = searchForMaxIteration(Path(scene.model_path))
        assert os.path.exists(scene.model_path), f"[ERROR] {scene.model_path} does not exist"
    else:
        raise AssertionError("[ERROR] Invalid type name")

    # get scene cameras
    scene_train_cams = scene.getTrainCameras()
    scene_test_cams = scene.getTestCameras()
    scene_cameras = scene_train_cams + scene_test_cams
    scene_cameras = sorted(scene_cameras.copy(), key=lambda x: x.fname)
    
    scene_cam_dict = dict()
    for cam in scene_cameras:
        fname = cam.fname
        scene_cam_dict[fname] = cam
    scene_fname_list = sorted(list(scene_cam_dict.keys()))

    scene.fmask_dict = None
    
    # ------------------------- load human datasets -------------------------
    # set hyperparameters
    human_sh_degree = human_train_opt.sh_degree
    human_view_dir_reg = human_train_opt.view_dir_reg

    human_path = Path(dataset.model_path) / human_dir
    human_model_dict = dict()
    pnum_list = sorted([p for p in os.listdir(human_path) if p.isdigit()])
    for pnum in pnum_list:
        human_model_dict[pnum] = human_path / pnum
    
    # Get prior human Gaussian checkpoint path, when available.
    if type == "test":
        human_load_path = Path(dataset.model_path) / exp_name
    elif data_phase == 2 and background_checkpoint and type == "train":
        # The human phase starts from the background checkpoint. Human Gaussians
        # are initialized from fitted SMPL assets unless a saved human PLY exists.
        human_load_path = Path(background_checkpoint).parent.parent
    else:
        human_load_path = None
    
    # set all smpls as neutral
    smpl_genders = ['neutral' for _ in range(len(human_model_dict))]

    # start loading human datas
    people_infos = []
    for i, pnum in enumerate(pnum_list):
        print(f"[INFO] Loading human {pnum} data")
        human_model_path = human_model_dict[pnum]
        human_data_path = _complete_refined_smpl_path(human_model_path)
        if human_data_path is not None:
            print(f"[INFO] Using refined SMPL for human {pnum}: {human_data_path}")
        else:
            human_data_path = human_model_path / "optimized.pkl" # contains SMPL + cameras
        human_mask_dir = _complete_support_mask_dir(human_model_path)
        if human_mask_dir is not None:
            print(f"[INFO] Using refined support masks for human {pnum}: {human_mask_dir}")
        else:
            human_mask_dir = human_model_path / 'masks' # personal masks
        if not Path(human_mask_dir).exists():
            human_mask_dir = ""
        
        # turn eval for testing
        if type == "test":
            _loaded_iter = loaded_iter
            _eval = True
        elif data_phase == 2 and background_checkpoint and type == "train":
            # Human phase: try to load saved human Gaussians if present.
            # Extract iteration number from checkpoint path
            checkpoint_iter = int(Path(background_checkpoint).parent.name.split('_')[-1])

            human_ply_path = human_load_path / f"iteration_{checkpoint_iter}" / f"human_{pnum}.ply"
            if human_ply_path.exists():
                _loaded_iter = checkpoint_iter
                print(f"[human] Loading human {pnum} from iteration {_loaded_iter}")
            else:
                _loaded_iter = None
                print(f"[human] Saved human {pnum} PLY not found; initializing from fitted SMPL")
            _eval = False
        else:
            _loaded_iter = None
            _eval = False
            
        # load human scene object
        # Background phase uses the init-frame SMPL for the canonical mesh.
        # Human phase uses SMPL for all matched raw-video frames.
        if data_phase == 1:
            # Background phase: load SMPL from the init frame for the canonical mesh.
            # Don't pass scene_fnames because GEN3C cameras (gen3c_XXXX) won't match SMPL frames (view_X_XXXXX)
            # Instead, just load all available SMPL data and HumanScene will use it for canonical mesh
            human_scene_fnames = []  # Empty list = load all available SMPL frames
        else:
            human_scene_fnames = scene_fname_list  # Filter to match scene cameras

        human_scene = HumanScene(
                            dataset,
                            human_data_path,
                            human_model_path,
                            human_load_path,
                            eval=_eval,
                            sh_degree=human_sh_degree,
                            scene_fnames=human_scene_fnames,
                            mask_path=human_mask_dir,
                            data_resolution=dataset.resolution,
                            load_iteration=_loaded_iter,
                            )

        person_gaussians = human_scene.gaussians
        if type == "train":
            person_gaussians.training_setup(human_train_opt)

        # cameras in human_scene contains only smpls, not images
        train_cameras = human_scene.getTrainCameras()
        test_cameras = human_scene.getTestCameras()
        cameras = train_cameras + test_cameras
        cameras = sorted(cameras.copy(), key=lambda x: x.fname)
        
        uids = [cam.uid for cam in cameras]
        fname_list = [cam.fname for cam in cameras]
        
        # extract smpl poses
        smpl_local_poses = []
        smpl_global_poses = []
        smpl_params = []
        bbox_list = []
        cam_centers = []
        
        largest_res = -1
        largest_img = None
        for cam in cameras:
            smpl_local_poses.append(cam.smpl_param[:,4:76])
            smpl_global_poses.append(cam.smpl_param[:,1:4])
            smpl_params.append(cam.smpl_param.clone().detach().float())
            bbox_list.append(cam.bbox is not None)

            # Get camera center for this SMPL frame
            # Background phase: cam.fname is a raw view frame while scene_cam_dict has GEN3C cameras.
            # Use the camera center from the human scene camera directly (it has camera info from COLMAP)
            if data_phase == 1:
                # Background phase: use the camera center from the fitted SMPL camera.
                cam_center = cam.camera_center.clone().detach().float().squeeze()
            else:
                # Human phase: look up raw-video scene cameras.
                cam_center = scene_cam_dict[cam.fname].camera_center.clone().detach().float().squeeze()
            cam_centers.append(cam_center)

            if max(cam.gt_image.shape) > largest_res:
                largest_img = cam.gt_image
                largest_res = max(cam.gt_image.shape)
            
        # smpl batch
        smpl_local_poses = torch.cat(smpl_local_poses, dim=0)
        smpl_local_poses = smpl_local_poses.float().cuda()
        smpl_global_poses = torch.cat(smpl_global_poses, dim=0)
        smpl_global_poses = smpl_global_poses.float().cuda()

        init_smpl_params = torch.cat(smpl_params, dim=0).cuda()
        smpl_scale = init_smpl_params[:, 0].mean().detach()

        # define smpl deformer
        smpl_gender = smpl_genders[i]
        beta = torch.from_numpy(human_scene.beta).float().cuda()
        smpl_canon_scale = 1.0

        # Create SMPLDeformer FIRST with beta that doesn't have requires_grad
        # This prevents creating computational graphs during initialization
        smpl_deformer = SMPLDeformer(gender=smpl_gender, beta=beta, smpl_scale=smpl_canon_scale)

        # set optimizers and camera centers for training
        if type == "train":
            smpl_local_poses = smpl_local_poses.detach()
            smpl_global_poses = smpl_global_poses.detach()
            smpl_scale = smpl_scale.detach().reshape(-1)
            beta = beta.detach()

            # calcuate camera centers and directions
            cam_centers = torch.stack(cam_centers, dim=0)
            cc_smpl_dir = smpl_global_poses.clone().detach() - cam_centers
        else:
            cam_centers = None
            cc_smpl_dir = None

        # extract SMPL joints and vertices in canonical space
        smpl_output = smpl_deformer.smpl_server(init_smpl_params)
        smpl_jnts = smpl_output['smpl_jnts'].detach().cpu()
        smpl_verts = smpl_output['smpl_verts'].detach().cpu()

        # initialize transform grid, if needed
        if type == "train":
            do_trans_grid = dataset.use_trans_grid
            if do_trans_grid:
                n_frames = len(human_scene.getTrainCameras())
                trans_grids, grid_optimizer = smpl_deformer.activate_trans_grid(n_frames=n_frames)

                if trans_grids is not None:
                    print(f"[INFO] trans grids activated, n_frames: {n_frames}")
                else:
                    print(f"[INFO] trans grids failed to be initalized. invalid n_frames: {n_frames}")
                    do_trans_grid = False
            else:
                trans_grids = None
                grid_optimizer = None
        else:
            do_trans_grid = False
            trans_grids = None
            grid_optimizer = None
        
        # misc dict
        if type == "train":
            misc_dict = dict(
                optimized_step=0
            )
        else:
            misc_dict = dict()

        people_infos.append(
                PersonTrain(
                    uids = uids,
                    fnames = fname_list,
                    smpl_local_poses = smpl_local_poses,
                    smpl_scale = smpl_scale,
                    smpl_global_poses = smpl_global_poses,
                    detected_bbox = bbox_list,
                    model_path = human_model_path,
                    beta = beta,
                    smpl_deformer = smpl_deformer,
                    gaussians = person_gaussians,
                    do_trans_grid = do_trans_grid,
                    trans_grids = trans_grids,
                    grid_optimizer = grid_optimizer,
                    view_dir_reg = human_view_dir_reg,
                    human_scene = human_scene,
                    person_number=pnum,
                    init_smpl_jnts = smpl_jnts,
                    cam_centers = cam_centers,
                    cc_smpl_dir = cc_smpl_dir,
                    representative_img = largest_img,
                    misc = misc_dict,
                )
            )

        if type == "train":
            # append initial vertices
            people_infos[-1].misc['smpl_verts'] = smpl_verts
    
    print(f"[INFO] Loaded scene data. {len(people_infos)} humans found.")
    
    return scene, scene_gaussians, people_infos
