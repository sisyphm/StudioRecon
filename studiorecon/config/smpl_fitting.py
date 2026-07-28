from dataclasses import dataclass


@dataclass
class SMPLFittingConfig:
    """Configuration for StudioRecon multi-view SMPL fitting.

    This is the single paper path: multi-view 3D-supervised SMPL fitting in
    the Pi3 coordinate scale.
    """

    data_path: str
    model_path: str
    scene_data_path: str | None = None
    gpu: int = 0
    skip_fitting: bool = False

    nlf_model_path: str = "checkpoints/nlf_l_multi_0.3.2.torchscript"
    smpl_model_path: str = "checkpoints/smpl"
    nlf_use_half_precision: bool = True
    nlf_num_aug: int = 1
    nlf_skeleton_name: str = "smpl_24"

    scale_n_iters: int = 100
    scale_bone_loss_weight: float = 1.0
    scale_beta_prior_weight: float = 1.0
    fit3d_n_iters: int = 30
    fit3d_beta_regularizer: float = 10.0
    gaussian_sigma: float = 1.0
    huber_delta: float = 0.5

    render_init_smpl: bool = False
    render_final_smpl: bool = True
    joint_threshold: float = 0.2
    use_wandb: bool = False
    wandb_project: str = "StudioRecon_smpl_fitting"
    wandb_name = None
    human_dir: str = "humans"
    match_threshold: float = 25.0
