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
import random
import json
import numpy as np

from typing import Any
from pathlib import Path

from studiorecon.gaussian.scene.gaussian_model import GaussianModel
from studiorecon.utils.system_utils import searchForMaxIteration
from studiorecon.data.camera_loader import cameraList_from_camInfos, camera_to_JSON

class Scene:
    '''
    Load scene cameras and background Gaussians.
    '''
    gaussians : GaussianModel
    def __init__(self, args: Any, gaussians : GaussianModel, scene_type: str, load_iteration=None,
                shuffle=False, resolution_scales=[1.0], fast_loader=False, view_dir_reg=False, init_opacity=0.1,
                exp_name=None, data_phase: int = 2):

        self.init_w_normal = view_dir_reg
        self.model_path = args.model_path
        if exp_name is not None:
            self.model_path = os.path.join(self.model_path, exp_name)
        self.loaded_iter = None
        self.gaussians = gaussians
        self.data_phase = data_phase  # 1=GEN3C background views, 2=raw human videos.

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "background", "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        if scene_type == "human":
            from studiorecon.data.dataset_readers import sceneLoadTypeCallbacks

            if data_phase == 1:
                print("[background] Loading GEN3C views at t=0")
                scene_info = sceneLoadTypeCallbacks["GEN3C"](args.source_path, args.model_path, args.eval)
            elif data_phase == 2:
                print("[human] Loading raw video frames for all timesteps")
                scene_info = sceneLoadTypeCallbacks["Composite"](args.source_path, args.model_path, args.eval)
            else:
                raise ValueError(f"Unsupported StudioRecon data phase: {data_phase}")
        else:
            raise Exception('[WARNING] Dataloader not implemented!')
    
        if not self.loaded_iter:
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
                
            with open(os.path.join(args.background_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            if fast_loader:
                self.train_cameras = scene_info.train_cameras
            else:
                self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, 
                                                                                resolution_scale, 
                                                                                args=args, 
                                                                                data_device="cuda"
                                                                                ) 
            
            if len(scene_info.test_cameras) > 0:
                print("Loading Test Cameras")
            else:
                print("No Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, 
                                                                                resolution_scale, 
                                                                                args=args, 
                                                                                data_device="cuda")


        if self.loaded_iter:
            print("Loading Optimized Point Clouds")
            self.gaussians.load_ply(os.path.join(self.model_path, "background", "point_cloud", f"iteration_{self.loaded_iter}.ply"))
        else:
            # Only initialize from point cloud if available
            # For the human phase, raw-video scenes load from the background checkpoint.
            if scene_info.point_cloud is not None:
                print("Loading Initial Point Clouds")
                self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, self.init_w_normal, init_opacity)
            else:
                print("Skipping point cloud initialization (will load from checkpoint)")
        
    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale] if len(self.train_cameras) > 0 else self.train_cameras

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale] if len(self.test_cameras) > 0 else self.test_cameras
    
    
        
class HumanScene(Scene):
    def __init__(
        self, 
        args: Any,
        human_path: Path, 
        model_path: Path, 
        load_path: Path,
        eval: bool=False, 
        sh_degree: int=0, 
        scene_fnames=[], 
        mask_path: str= "", 
        load_iteration=None, 
        resolution_scales=[1.0], 
        init_opacity: float=0.9, 
        data_resolution=1,
        ):
        self.init_w_normal = True
        self.gaussians = GaussianModel(sh_degree)
        self.loaded_iter = None
        self.model_path = model_path
        self.load_path = load_path
        pnum = model_path.name

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(str(self.load_path))
            else:
                self.loaded_iter = load_iteration
            print(f"Loading trained human model {pnum} at iteration {self.loaded_iter}")

        self.train_cameras = {}
        self.test_cameras = {}
        from studiorecon.data.dataset_readers import sceneLoadTypeCallbacks

        human_scene_info = sceneLoadTypeCallbacks["Human"](
            human_path, 
            eval, 
            scene_fnames=scene_fnames, 
            person_mask_path=mask_path,
            args=args  # Pass config for upsampling
            )
        self.beta = human_scene_info.train_cameras[0].smpl_param[0, -10:].astype(np.float32) # first frame SMPL beta

        # setting for define gaussian scale (which is critical for gaussin radius)        
        self.cameras_extent = human_scene_info.nerf_normalization["radius"]

        # make cameras
        data_device = "cpu"     # for faster train, u can set it as 'cuda', but would be super heavy
        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(
                                human_scene_info.train_cameras,
                                resolution_scale,
                                args,
                                data_resolution,
                                data_device,
                                )
            if len(human_scene_info.test_cameras) > 0:
                print("Loading Test Cameras")
            else:
                print("No Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(
                                    human_scene_info.test_cameras, 
                                    resolution_scale, 
                                    args,
                                    data_resolution, 
                                    data_device, 
                                    )

        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(str(self.load_path), f"iteration_{self.loaded_iter}", f"human_{pnum}.ply"))
            print(f"Loaded Optimized Point Clouds from {str(self.load_path)}")
        else:
            self.gaussians.create_from_pcd(human_scene_info.point_cloud, self.cameras_extent, self.init_w_normal, init_opacity)
            print("Loaded Initial Point Clouds")
