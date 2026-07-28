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

from argparse import ArgumentParser, Namespace
import sys
import os


class HumanOptimizationParams:
    def __init__(self):
        # learning rate
        self.position_lr_init = 0.001           # 0.00016
        self.position_lr_final = 0.000002        # 0.00 00 016
        self.position_lr_delay_mult = 0.02      # 0.01
        self.position_lr_max_steps = 6000       # 30_000
        self.feature_lr = 0.0025                  # 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005                 # 0.005 (original)
        self.rotation_lr = 0.001
        # weights
        self.percent_dense = 0.01                # 0.01   if low : less clone more split. 
        self.lambda_dssim = 0.2
        self.lambda_mask = 0.01
        self.lambda_trans_reg = 0.1    
        # iteration settings
        self.densification_interval = 500 # NOTE 500        # originally: 100 
        self.opacity_reset_interval = 1500       # (do reset on time (after double densification))
        self.densify_from_iter = 1500 # NOTE 500
        self.densify_until_iter = 1500  # Stop early - humans are already initialized from the background phase
        # hyperparameters
        self.clip_init_smpl_opacity = False
        self.smpl_opacity_clip_min = 0.9 # x1/4 then original method 
        self.densify_grad_threshold = 0.00005   # x1/4 then original method          

        # ------------------------------ SMPL related fitting options ------------------------------
        self.do_smpl_mod = True
        self.fix_init_smpls_verts = False            #  If True, THE GS corresponding to the initial SMPL vertices does not be pruned and instead, returns initial points
        self.track_gs_parent_id = True              # We always need to track it's parent

        self.allow_init_smpl_splitting = True
        self.allow_init_smpl_cloning = True
        self.allow_init_smpl_pruning = False

        self.split_sharp_gaussian = False # regularizing Long (sharp) gaussian
        
        # ------------------------------ Human Gaussian settings ------------------------------
        self.sh_degree = 2
        self.view_dir_reg = False

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t is bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t is bool:
                    if value:
                        group.add_argument("--no_" + key, default=value, action="store_false")
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()

        skip_lists = []
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                if arg[0] in skip_lists:
                    continue
                setattr(group, arg[0], arg[1])
            elif arg[0][:3] == "no_" and arg[0][3:] in vars(self):
                if not arg[1]:
                    print(f"turning off {arg[0][3:]} {arg[1]}")
                    setattr(group, arg[0][3:], False)
                    skip_lists.append(arg[0][3:])
        return group


class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        # paths & main options
        self._source_path = ""
        self._model_path = ""
        self._background_path = ""
        self.mask_path = ""
        self.smpl_model_path = "checkpoints/smpl"
        self._images = "images"
        self.data_device = "cuda"
        self.sh_degree = 3                                      # SH degree for scene
        self._resolution = -1
        
        # bool options
        self.eval = False
        self.eval_with_black_bg = False
        self.use_canon = False                                  
        self.use_canon_single_camera = False                    # Valid only if it's training canonical (use single forward camera)
        self._white_background = False
        self.random_background = False
        self._opt_smpl = False
        self.use_trans_grid = False
        self.smpl_view_dir_reg = True
        self.clip_init_smpl_opacity = False                             # clip SMPL init opacity 
        
        self.use_lpips_loss = False
        self.use_density_reg_loss = False
        self.use_mask_loss = False                                   # If True, get mask loss  
        
        # hyperparams
        self.iter_clip_person_shs = 10                            # clip shs every n iters
        self.smpl_opacity_clip_min = 0.7
        self.human_sh_degree = 2
        self.human_sh_degree_enlarge_interval = 2000        # prev: 1500
        self.dilate_ratio = 0.00
        
        # ------------------------------ SMPL Upsampling ------------------------------
        self.upsample_smpl_subdivisions = 2  # Number of mesh subdivisions (0=disabled, 1=~27k verts, 2=~110k verts)

        # ------------------------------ SMPL optimization ------------------------------
        self.iter_fix_smpl_init_verts = 0 # NOTE 1500                        # from this iter, SMPL vertices move freely
        self.iter_smpl_densify = 1500 # NOTE 1500                              # Option, that turning on densify & splitting of human gaussians
        self.iter_densify_smpl_until = 1500  # Stop early - humans are already initialized from the background phase
        self.person_smpl_reset = -200000                        # do reset right after second densification. (just skip resetting here)
        self.iter_prune_smpl_until = 7000 # NOTE 7000                       # Prune invalid points until 7000 iterations

        # ------------------------------ Refinement ------------------------------
        self.start_deform = 3000 # NOTE 2000
        self.human_smpl_refinement = False
        self.human_smpl_refinement_start = 100
        self.human_smpl_refinement_stop = 0
        self.human_smpl_refine_translation = True
        self.human_smpl_refine_pose = True
        self.human_smpl_translation_control_interval = 8
        self.human_smpl_pose_control_interval = 24
        self.human_smpl_max_translation_delta = 0.12
        self.human_smpl_max_pose_delta = 0.25
        
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        self.view_dir_reg = False
        self.disc_gaussian = False
        self.log_interval = 100
        self.render_type = "wave" # gt / wave / circle / fix
        self.use_wandb = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        # iteration settings
        self.iterations = 15_000
        self.densification_interval = 500  # Match background training to prevent Gaussian explosion
        self.opacity_reset_interval = 500
        self.densify_from_iter = 500 # NOTE 500
        self.densify_until_iter = 1000  # Stop early - humans are already initialized from the background phase
        self.densify_grad_threshold = 0.0002
        self.max_background_gaussians = 1_000_000
        self.background_densify_fraction = 0.2
        self.freeze_opacity_until_iter = 3000 # Freeze opacity to force pose optimization
        self.deform_lr_max_steps = 40_000
        # learning rate
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 10_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        # weights
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.lambda_mask = 0.01      
        self.lambda_lpips = 0.1
        self.lambda_density_reg = 0.1
        self.lambda_trans_reg = 10
        self.lambda_init_smpl_verts_reg = 1e6
        self.lambda_rgb_loss = 1e4
        self.lambda_opacity_reg = 1e-5 # 1e-3
        self.lambda_color_reg = 1e-5
        self.lambda_pose_reg = 50.0 # NOTE 10.0                             # Temporal smoothness for SMPL pose
        self.human_smpl_translation_lr = 1.0e-4
        self.human_smpl_pose_lr = 3.0e-5
        self.lambda_human_smpl_prior = 1.0
        self.lambda_human_smpl_smooth = 0.25
        self.lambda_human_smpl_acceleration = 80.0

        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v is not None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
