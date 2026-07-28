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


import cv2
import torch
import numpy as np
from tqdm import tqdm


from studiorecon.gaussian.rendering.gaussian_renderer import background_render, composite_render, canonical_render
from studiorecon.gaussian.rendering.smpl_renderer import render_smpl
from studiorecon.gaussian.deformation.deform_branch import get_residuals # deformation model
from studiorecon.data.camera_loader import gen_canon_cams
from studiorecon.gaussian.scene.cameras import Camera

from studiorecon.utils.io_utils import save4images, save2images, save_rgb_image, save_video
from studiorecon.utils.image_utils import draw_bbox_w_pid, draw_bodypose_with_color


# ============================== for SMPL fitting ==============================
def render_smpl_full(
    cfg,
    save_path,
    video_name,
    img_dict,
    camdicts,
    shot_dicts,
    smpl_model,
    device,
    view_2d_detections=None,
    skeleton_mode='op25'
):
    '''
    Save video with the projected SMPLs.

    Args:
        view_2d_detections: Optional dict for drawing 2D poses/bboxes from a different view
                           (e.g., when rendering view_0 with optimized SMPL from view_3)
        skeleton_mode: Skeleton drawing mode - 'op25' for DWPose convention (swapped feet),
                      'op25_comotion' for CoMotion/SMPL standard (correct feet)
    '''
    # Map frame names by timestep for cross-view rendering
    # shot_dicts has optimized SMPL with view_3 frame names
    # img_dict has current view frame names (e.g., view_0_00001)
    # We need to map: view_0_00001 -> timestep 1 -> view_3_00001 (get SMPL)

    timestep_mapped_shot_dicts = {}
    for shot_id, shot_dict in shot_dicts.items():
        timestep_mapped_shot_dicts[shot_id] = {}
        for pnum, person_dict in shot_dict.items():
            timestep_mapped_shot_dicts[shot_id][pnum] = {}

            # Build timestep -> SMPL mapping from optimized results
            timestep_to_smpl = {}
            for ref_fname, frame_data in person_dict.items():
                # Extract timestep from reference frame (e.g., "view_3_00042" -> 42)
                timestep = int(ref_fname.split('_')[-1])
                timestep_to_smpl[timestep] = frame_data

            # Map current view frames to optimized SMPL by timestep
            for curr_fname in img_dict.keys():
                # Extract timestep from current frame (e.g., "view_0_00042" -> 42)
                curr_timestep = int(curr_fname.split('_')[-1])

                # Look up optimized SMPL for this timestep
                if curr_timestep in timestep_to_smpl:
                    timestep_mapped_shot_dicts[shot_id][pnum][curr_fname] = timestep_to_smpl[curr_timestep]

    # Render SMPL meshes using timestep-mapped data
    # Only use cameras that have corresponding images in img_dict.
    # Otherwise SMPL is projected with wrong camera (e.g., view_0 camera for view_3 image)
    filtered_camdicts = {fname: cam for fname, cam in camdicts.items() if fname in img_dict}
    
    smpl_render_dicts, smpl_render_alpha_dicts = render_smpl(
        filtered_camdicts,  # Only cameras matching img_dict!
        timestep_mapped_shot_dicts,
        smpl_model,
        device
    )


    for fname, smpl_render_img in tqdm(smpl_render_dicts.items(), total=len(smpl_render_dicts), desc="Exporting"):
        # Skip frames without source images
        if fname not in img_dict:
            continue

        fid = int(fname.split("_")[-1])-1
        alpha_rendering = smpl_render_alpha_dicts[fname] / 255.
        alpha_rendering = alpha_rendering[..., None]
        img = img_dict[fname]
        alpha_rendering *= 0.8
        img = img * (1 - alpha_rendering) + smpl_render_img * alpha_rendering
        img = img.copy()

        # Draw 2D bboxes and skeletons from view-specific detections (if provided)
        detections_to_draw = view_2d_detections if view_2d_detections is not None else timestep_mapped_shot_dicts

        for shot_id, shot_dict in detections_to_draw.items():
            for pnum, person_dict in shot_dict.items():
                if fname not in person_dict:
                    continue
                frame_result = person_dict[fname]
                if frame_result.get('bbox') is not None:
                    img = draw_bbox_w_pid(img, frame_result['bbox'], (255, 0, 0), pid=pnum)
                if frame_result.get('body') is not None:
                    _body_jnts = []
                    for jnt in frame_result['body']:
                        if jnt.isnan().all():
                            _body_jnts.append(None)
                        elif jnt[-1] < cfg.joint_threshold:
                            _body_jnts.append(None)
                        else:
                            _body_jnts.append(jnt)
                    img = draw_bodypose_with_color(img, _body_jnts, img.shape[:2], (0, 255, 0), mode=skeleton_mode)
        cv2.imwrite(str(save_path / f"{fid:05d}.jpg"), img)
    save_video(save_path, f"{video_name}.mp4", fps=30, format="jpg")

# ============================== for human training ==============================
def render_log_images(save_path, viewpoint_cam, scene_gaussians, people_infos, pipe, background, d_color, d_opacity, iteration):
    '''
    Save log image of the GT, rendered humans, and background.
    '''
    log_human_render_pkg = composite_render(viewpoint_cam, scene_gaussians, people_infos, pipe, background, d_color, d_opacity,
                                            scaling_modifier = 1.0, override_color = None, render_only_people=True)
    log_comp_render_pkg = composite_render(viewpoint_cam, scene_gaussians, people_infos, pipe, background, d_color, d_opacity,
                                            scaling_modifier = 1.0, override_color = None, render_only_people=False)
    log_background_render_pkg = background_render(viewpoint_cam, scene_gaussians, pipe, background)
    gt_image = viewpoint_cam.gt_image

    # Handle frames where no humans are visible in the human phase.
    if log_human_render_pkg is None:
        # Create black image as the no-visible-human fallback.
        log_img_humans_only = torch.zeros_like(gt_image)
    else:
        log_img_humans_only = log_human_render_pkg["render"]
        log_img_humans_only[log_img_humans_only > 1] /= log_img_humans_only[log_img_humans_only > 1] # (turn off saturated points)

    log_img_composite = log_comp_render_pkg["render"]
    log_img_composite[log_img_composite > 1] /= log_img_composite[log_img_composite > 1] # (turn off saturated points)
    log_img_background = log_background_render_pkg["render"]
    log_img_background[log_img_background > 1] /= log_img_background[log_img_background > 1] # (turn off saturated points)

    # Apply occlusion handling to the human-only render for logging.
    if hasattr(viewpoint_cam, 'occlusion_mask') and viewpoint_cam.occlusion_mask is not None:
        occlusion_mask = viewpoint_cam.occlusion_mask.cuda()
        bg_tensor = background.view(3, 1, 1)
        
        # Resize occlusion mask if needed
        if occlusion_mask.shape[1:] != log_img_humans_only.shape[1:]:
             occlusion_mask = torch.nn.functional.interpolate(
                occlusion_mask[None], size=log_img_humans_only.shape[1:], mode='nearest'
            )[0]

        # Erase occluded part and fill with background color
        # This visualizes what the model "sees" of the human after occlusion handling
        log_img_humans_only = log_img_humans_only * (1.0 - occlusion_mask) + bg_tensor * occlusion_mask

    # Add a mask overlay for alignment checks.
    # Overlay GT mask (semi-transparent red) on log_img_composite and gt_image
    # to verify mask accuracy and pose alignment.
    if viewpoint_cam.gt_mask is not None:
        gt_mask = viewpoint_cam.gt_mask.cuda()
        # Resize if needed
        if gt_mask.shape[1:] != log_img_composite.shape[1:]:
            gt_mask = torch.nn.functional.interpolate(
                gt_mask[None], size=log_img_composite.shape[1:], mode='nearest'
            )[0]
        
        # Create red overlay: [1, 0, 0]
        red_overlay = torch.tensor([1.0, 0.0, 0.0], device=gt_mask.device).view(3, 1, 1)
        alpha = 0.3 # Transparency level
        
        # Apply overlay where mask is active (gt_mask > 0.5)
        # We blend: Original * (1 - alpha) + Red * alpha
        mask_indices = gt_mask > 0.5
        mask_indices = mask_indices.repeat(3, 1, 1)
        
        # Apply to Composite Render
        log_img_composite[mask_indices] = log_img_composite[mask_indices] * (1.0 - alpha) + red_overlay.expand_as(log_img_composite)[mask_indices] * alpha
        
        # Apply to GT Image (clone first to avoid modifying original)
        gt_image = gt_image.clone()
        gt_image[mask_indices] = gt_image[mask_indices] * (1.0 - alpha) + red_overlay.expand_as(gt_image)[mask_indices] * alpha

    save4images(log_img_composite, log_img_humans_only, log_img_background, gt_image, path=save_path / f"{int(iteration):05d}.png")

def render_deform_images(save_path, viewpoint_cam, scene_gaussians, people_infos, pipe, background, d_color, d_opacity, iteration):
    '''
    Save deformation comparison images used during human-phase training.
    '''
    comp_render_pkg = composite_render(viewpoint_cam, scene_gaussians, people_infos, pipe, background, 0., 0., 
                                            scaling_modifier = 1.0, override_color = None, render_only_people=False)
    comp_render_w_deform_pkg = composite_render(viewpoint_cam, scene_gaussians, people_infos, pipe, background, d_color, d_opacity, 
                                            scaling_modifier = 1.0, override_color = None, render_only_people=False)

    comp_img_w_deform = comp_render_w_deform_pkg["render"]
    comp_img_w_deform[comp_img_w_deform > 1] /= comp_img_w_deform[comp_img_w_deform > 1] # (turn off saturated points)
    
    comp_img_wo_deform = comp_render_pkg["render"]
    comp_img_wo_deform[comp_img_wo_deform > 1] /= comp_img_wo_deform[comp_img_wo_deform > 1] # (turn off saturated points)
    
    save2images(comp_img_wo_deform, comp_img_w_deform, path=save_path / f"{int(iteration):05d}.png")

def render_canonical_images(save_path, people_infos, pipe, background, d_color, d_opacity, iteration):
    '''
    Save canonical images of the humans.
    '''
    canon_views = gen_canon_cams(res=512)
    cam_back = canon_views[0]
    cam_front = canon_views[len(canon_views)//2]

    residual_idx_offset = 0 # residual offset for deformation output
    for idx, person_info in enumerate(people_infos):
        pnum = person_info.person_number
        
        person_save_path = save_path / str(pnum)
        person_save_path.mkdir(exist_ok=True)
        
        person_info = people_infos[idx]

        num_gaussians = person_info.gaussians.get_xyz.shape[0]
        if isinstance(d_color, torch.Tensor) and isinstance(d_opacity, torch.Tensor):
            person_d_color = d_color[residual_idx_offset:residual_idx_offset+num_gaussians]
            person_d_opacity = d_opacity[residual_idx_offset:residual_idx_offset+num_gaussians]
        else:
            person_d_color = d_color
            person_d_opacity = d_opacity

        # Render front & back 
        front_canon_image = canonical_render(cam_front, person_info.gaussians, pipe, background, person_d_color, person_d_opacity)["render"].detach().cpu()
        back_canon_image = canonical_render(cam_back, person_info.gaussians, pipe, background, person_d_color, person_d_opacity, deformer=person_info.smpl_deformer)["render"].detach().cpu()
        front_canon_image[front_canon_image > 1] /= front_canon_image[front_canon_image > 1] # (turn off saturated points)
        back_canon_image[back_canon_image > 1] /= back_canon_image[back_canon_image > 1] # (turn off saturated points)

        save2images(front_canon_image, back_canon_image, path=person_save_path / f"{iteration:05d}.png")
        residual_idx_offset+=num_gaussians

def render_full_video(
    save_path,
    scene,
    people_infos,
    pipe,
    background,
    deform_pipe, start_deform, use_deform,
    iteration, 
    type="gt",
    render_only_people=False,
    delete_pid=None,
    offset_pid=None,
    offset_xyz=None,
    trajectory_scale=1.0,
):
    '''
    Save video of the all rendered views of the scene with various camera trajectories.
    '''
    scene_extent = float(getattr(scene, "cameras_extent", 1.0) or 1.0)
    train_cameras = scene.getTrainCameras().copy()
    test_cameras = scene.getTestCameras().copy()
    if len(test_cameras) > 0:
        full_cameras = train_cameras + test_cameras
    else:
        full_cameras = train_cameras
    full_cameras = sorted(full_cameras.copy(), key=lambda x: x.fname)
    scene_gaussians = scene.gaussians
    
    # calculate mean opacity and color
    if iteration >= start_deform and use_deform:
        print("Calculating mean opacity and color for interpolation")
        res_dict = calculate_residuals_full(scene, people_infos, pipe, background, deform_pipe, full_cameras, delete_pid)
        mean_opacity = res_dict["mean_opacity"]
        mean_color = res_dict["mean_color"]
        gmask_list = res_dict["gmask_list"]
        keep_mask = res_dict.get("keep_mask", None)

    if type == "mean" or type == "mean_circle":
        Rs = np.array([cam.R for cam in full_cameras])
        Ts = np.array([cam.T for cam in full_cameras])
        
        # Smooth Rs using slerp and Ts using gaussian filter
        from scipy.ndimage import gaussian_filter1d
        from scipy.spatial.transform import Rotation as R
        sigma = 10.0
        
        # Convert rotation matrices to quaternions for slerp
        rotations = R.from_matrix(Rs)
        quats = rotations.as_quat()
        
        # Apply gaussian smoothing to quaternions
        smooth_quats = np.zeros_like(quats)
        for i in range(quats.shape[1]):
            smooth_quats[:, i] = gaussian_filter1d(quats[:, i], sigma=sigma, mode='nearest')
        
        # Normalize quaternions and convert back to rotation matrices
        smooth_quats = smooth_quats / np.linalg.norm(smooth_quats, axis=1, keepdims=True)
        smooth_Rs = R.from_quat(smooth_quats).as_matrix()
        
        # Smooth translation vectors
        smooth_Ts = np.zeros_like(Ts)
        for i in range(Ts.shape[1]):
            smooth_Ts[:, i] = gaussian_filter1d(Ts[:, i], sigma=sigma, mode='nearest')
    
    # render
    for cam_id, viewpoint_cam in tqdm(enumerate(full_cameras), desc="Rendering", total=len(full_cameras)):
        if iteration < start_deform or not use_deform:
            d_color, d_opacity = 0.0, 0.0
        else:
            # Re-calculate residuals for this frame to save memory
            d_c, d_o = get_residuals(people_infos, deform_pipe, viewpoint_cam.fname, len(full_cameras))
            
            # Handle delete_pid if needed
            if keep_mask is not None:
                d_c = d_c[keep_mask]
                d_o = d_o[keep_mask]
                
            d_opacity = d_o * gmask_list[cam_id] + mean_opacity * (~gmask_list[cam_id]) # (N, 1)
            d_color = d_c * gmask_list[cam_id] + mean_color * (~gmask_list[cam_id]) # (N, 3)
        
        if type == "gt":
            render_path = save_path / f"render_{int(iteration):05d}"
            render_path.mkdir(parents=True, exist_ok=True)
            cam = viewpoint_cam
        elif type == "wave" or type == "circle":
            render_path = save_path / f"novel_{int(iteration):05d}"
            render_path.mkdir(parents=True, exist_ok=True)
            
            if type == "wave": # dolly in and out along the view direction
                interval = 100
                # Amplitude is a fraction of the scene radius. Cameras sit close
                # to the scene bounds, so large excursions push the camera through
                # walls or into geometry; keep the dolly gentle.
                scale = 0.2 * scene_extent
                offset = (0., 0., 0.)
                shift = (0, 0, -np.sin(cam_id * (2 * np.pi / interval)) * scale)
            elif type == "circle": # circle around the trajectory
                interval = 100
                scale = 1 # 0.045 
                offset = (0, 0, 0) # (0.0, 0.0, -0.09)
                shift = (np.sin(cam_id * (2 * np.pi / interval)) * scale, np.cos(cam_id * (2 * np.pi / interval)) * scale, 0)
            # Trajectory magnitudes are expressed for a unit-scale scene; scale
            # them so the camera path stays proportional to this scene.
            shift = tuple(v * trajectory_scale for v in shift)
            offset = tuple(v * trajectory_scale for v in offset)
            cam = Camera(uid=viewpoint_cam.uid,
                  fname=viewpoint_cam.fname,
                  R=viewpoint_cam.R,
                  T=np.array([viewpoint_cam.T[0]+shift[0]+offset[0], viewpoint_cam.T[1]+shift[1]+offset[1], viewpoint_cam.T[2]+shift[2]+offset[2]]),
                  FoVx=viewpoint_cam.FoVx,
                  FoVy=viewpoint_cam.FoVy,
                  cx=viewpoint_cam.cx,
                  cy=viewpoint_cam.cy,
                  image = None, mask = None, depth = None,
                  image_width=viewpoint_cam.image_width,
                  image_height=viewpoint_cam.image_height)
        elif type == "fix" or type == "fix_circle":
            render_path = save_path / f"novel_{int(iteration):05d}"
            render_path.mkdir(parents=True, exist_ok=True)
            
            fix_idx = 0
            if type == "fix":
                offset = (0.0, 0, -0.2)
                shift = (0, 0, 0)
            elif type == "fix_circle":
                interval = 100
                scale = 0.25 * scene_extent
                offset = (0, 0, 0)
                shift = (np.sin(cam_id * (2 * np.pi / interval)) * scale * 0.7, 0, np.cos(cam_id * (2 * np.pi / interval)) * scale * 1.2)
                # shift = (np.sin(cam_id * (2 * np.pi / interval)) * scale * 0.7, 0, np.cos(cam_id * (2 * np.pi / interval)) * scale * 1.2)
            
            # Trajectory magnitudes are expressed for a unit-scale scene; scale
            # them so the camera path stays proportional to this scene.
            shift = tuple(v * trajectory_scale for v in shift)
            offset = tuple(v * trajectory_scale for v in offset)
            cam = Camera(uid=viewpoint_cam.uid,
                  fname=viewpoint_cam.fname,
                  R=train_cameras[fix_idx].R,
                  T=np.array([train_cameras[fix_idx].T[0]+shift[0]+offset[0], train_cameras[fix_idx].T[1]+shift[1]+offset[1], train_cameras[fix_idx].T[2]+shift[2]+offset[2]]),
                  FoVx=train_cameras[fix_idx].FoVx * 1.1,
                  FoVy=train_cameras[fix_idx].FoVy * 1.1,
                  cx=train_cameras[fix_idx].cx,
                  cy=train_cameras[fix_idx].cy,
                  image = None, mask = None, depth = None,
                  image_width=train_cameras[fix_idx].image_width,
                  image_height=train_cameras[fix_idx].image_height)
        elif type == "mean" or type == "mean_circle":
            render_path = save_path / f"novel_{int(iteration):05d}"
            render_path.mkdir(parents=True, exist_ok=True)
            
            
            
            if type == "mean":
                offset = (0, 0, 0) # (0.1, 0, 0.4)
                shift = (0, 0, 0)
            elif type == "mean_circle":
                interval = 100
                scale = 0.1
                offset = (0.0, 0.05, 0.0)
                shift = (np.sin(cam_id * (2 * np.pi / interval)) * scale, 0, np.cos(cam_id * (2 * np.pi / interval)) * scale)

            # Trajectory magnitudes are expressed for a unit-scale scene; scale
            # them so the camera path stays proportional to this scene.
            shift = tuple(v * trajectory_scale for v in shift)
            offset = tuple(v * trajectory_scale for v in offset)
            cam = Camera(uid=viewpoint_cam.uid,
                  fname=viewpoint_cam.fname,
                  R=smooth_Rs[cam_id],
                  T=smooth_Ts[cam_id] + np.array(shift) + np.array(offset),
                  FoVx=viewpoint_cam.FoVx,
                  FoVy=viewpoint_cam.FoVy,
                  cx=viewpoint_cam.cx,
                  cy=viewpoint_cam.cy,
                  image = None, mask = None, depth = None,
                  image_width=viewpoint_cam.image_width,
                  image_height=viewpoint_cam.image_height)
        else:
            raise ValueError(f"Invalid type: {type}")
        if delete_pid == -1:
            frame_render_pkg = background_render(cam, scene_gaussians, pipe, background)
        else:
            frame_render_pkg = composite_render(cam, scene_gaussians, people_infos, pipe, background, d_color, d_opacity, 
                                                scaling_modifier = 1.0, override_color = None, render_only_people=render_only_people, 
                                                offsets=offset_xyz, offset_id=offset_pid, delete_pid=delete_pid)

        render_frame = frame_render_pkg["render"]
        render_frame[render_frame > 1] /= render_frame[render_frame > 1] # (turn off saturated points)
        save_rgb_image(render_frame, path=render_path / f"{cam_id:05d}.png")
    if delete_pid is not None:
        video_name = f"deletion_{iteration:05d}.mp4"
    elif offset_pid is not None:
        video_name = f"relocation_{iteration:05d}.mp4"
    elif type == "gt":
        video_name = f"render_{iteration:05d}.mp4"
    else:
        video_name = f"novel_{iteration:05d}.mp4"
    save_video(render_path, video_name, fps=30)

def render_full_canonical(save_path,
                          people_infos, 
                          pipe, 
                          background,
                          d_color, d_opacity, 
                          iteration):
    '''
    Save video of canonical humans with rotation.
    '''
    canon_views = gen_canon_cams(res=512)

    residual_idx_offset = 0 # residual offset for deformation output
    for idx, person_info in enumerate(people_infos):
        pnum = person_info.person_number
        
        person_save_path = save_path / f"human_{str(pnum)}"
        person_save_path.mkdir(exist_ok=True)
        
        person_info = people_infos[idx]
            
        for idx, cam in tqdm(enumerate(canon_views), desc="Rendering", total=len(canon_views)):

            num_gaussians = person_info.gaussians.get_xyz.shape[0]
            if isinstance(d_color, torch.Tensor) and isinstance(d_opacity, torch.Tensor):
                person_d_color = d_color[residual_idx_offset:residual_idx_offset+num_gaussians]
                person_d_opacity = d_opacity[residual_idx_offset:residual_idx_offset+num_gaussians]
            else:
                person_d_color = d_color
                person_d_opacity = d_opacity

            # Render front & back 
            canon_image = canonical_render(cam, person_info.gaussians, pipe, background, person_d_color, person_d_opacity)["render"].detach().cpu()
            canon_image[canon_image > 1] /= canon_image[canon_image > 1] # (turn off saturated points)
            save_rgb_image(canon_image, path=person_save_path / f"{idx:05d}.png")
        residual_idx_offset+=num_gaussians
        save_video(person_save_path, f"canonical_{pnum}_{iteration:05d}.mp4", fps=5, format="png")

@torch.no_grad()
def calculate_residuals_full(
    scene,
    people_infos,
    pipe,
    background,
    deform_pipe,
    full_cameras,
    delete_pid=None,
): 
    '''
    Calculate opacity and color residuals for all cameras.
    '''
    # get opacity and color residuals for all cameras
    gmask_list = []
    
    # Iterative accumulation to save memory
    acc_opacity = None
    acc_color = None
    acc_count = None
    
    # Pre-calculate keep_mask for delete_pid
    keep_mask = None
    if delete_pid is not None:
        keep_mask_list = []
        for pnum, person_info in enumerate(people_infos):
            n_points = person_info.gaussians.get_n_points
            if pnum == delete_pid:
                keep_mask_list.append(torch.zeros(n_points, dtype=torch.bool, device="cuda"))
            else:
                keep_mask_list.append(torch.ones(n_points, dtype=torch.bool, device="cuda"))
        keep_mask = torch.cat(keep_mask_list) # (N,)

    for cam in full_cameras:
        d_c, d_o = get_residuals(people_infos, deform_pipe, cam.fname, len(full_cameras))
        # mask out foreground area
        render_result = composite_render(cam, scene.gaussians, people_infos, pipe, background, d_c, d_o, 
                                            scaling_modifier = 1.0, override_color = None, render_only_people=True, 
                                            delete_pid=delete_pid)
        
        # Handle case where no humans are visible in this frame
        if render_result is None:
            # Create default mask (all False) for this camera
            N = d_o.shape[0]
            gs_mask = torch.zeros(N, dtype=torch.bool, device=d_o.device)
            gmask_list.append(gs_mask)
            
            # Initialize accumulators if needed
            if acc_opacity is None:
                acc_opacity = torch.zeros((N, 1), device=d_o.device)
                acc_color = torch.zeros((N, 3), device=d_c.device)
                acc_count = torch.zeros((N, 1), device=d_o.device)
            continue
        
        uv = render_result["uv"]
        valid_uv = (
            (uv[:, 0] >= 0) & (uv[:, 0] < cam.image_height) &
            (uv[:, 1] >= 0) & (uv[:, 1] < cam.image_width)
        )
        gs_mask = torch.ones(uv.shape[0], dtype=torch.bool, device=uv.device)
        gs_mask = gs_mask * valid_uv # (N,)
        
        # Handle delete_pid in gs_mask (set deleted points to False)
        if keep_mask is not None:
            gs_mask = gs_mask & keep_mask
            
        gmask_list.append(gs_mask)
        
        # Initialize accumulators if needed
        if acc_opacity is None:
            N = d_o.shape[0]
            acc_opacity = torch.zeros((N, 1), device=d_o.device)
            acc_color = torch.zeros((N, 3), device=d_c.device)
            acc_count = torch.zeros((N, 1), device=d_o.device)
            
        # Accumulate (only valid points contribute)
        valid = gs_mask.unsqueeze(-1)
        acc_opacity += d_o * valid
        acc_color += d_c * valid
        acc_count += valid.float()
    
    gmask_list = torch.stack(gmask_list, dim=0).unsqueeze(-1) # (B, N, 1)
    
    # Calculate means
    count_per_n = acc_count.clamp(min=1)
    mean_opacity = acc_opacity / count_per_n
    mean_color = acc_color / count_per_n

    # Filter out deleted person from results
    if keep_mask is not None:
        mean_opacity = mean_opacity[keep_mask]
        mean_color = mean_color[keep_mask]
        # gmask_list is (B, N, 1), we need to slice dim 1
        gmask_list = gmask_list[:, keep_mask, :]

    _return = {
        "mean_opacity": mean_opacity,
        "mean_color": mean_color,
        "gmask_list": gmask_list,
        "keep_mask": keep_mask, # Return this so render_full_video can use it
    }
    return _return
