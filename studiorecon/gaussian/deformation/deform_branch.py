import torch
from studiorecon.gaussian.deformation.deform_net import DeformNetwork
import os
from studiorecon.utils.general_utils import get_expon_lr_func

def get_residuals(people_infos, deform, fid, total_frame):
    means3D_canonical_people = []
    for pi in people_infos:
        person_xyz = pi.gaussians.get_xyz
        means3D_canonical_people.append(person_xyz)
    if person_xyz is not None:
        person_batch_gaussians = torch.cat(means3D_canonical_people, dim=0).contiguous() # concat all gaussians
        N = person_batch_gaussians.shape[0] # number of gaussians
        
        time_step = int(fid.split('_')[-1])
        time_input = torch.tensor(time_step).unsqueeze(0).expand(N, -1).cuda()
        d_color, d_opacity = deform.step(person_batch_gaussians.detach(), time_input)
    else:
        d_color, d_opacity = 0.0, 0.0
    return d_color, d_opacity

class DeformModel:
    def __init__(self):
        self.deform = DeformNetwork().cuda()
        self.optimizer = None
        self.spatial_lr_scale = 5

    def step(self, xyz, time_emb, batch_size=10000):
        """
        Process Gaussians in batches to avoid OOM.
        Pre-allocates output to avoid memory accumulation during concatenation.
        
        Args:
            xyz: [N, 3] Gaussian positions
            time_emb: [N, 1] time embeddings
            batch_size: Number of Gaussians to process at once
        """
        N = xyz.shape[0]
        
        if N <= batch_size:
            # Small enough to process in one go
            return self.deform(xyz, time_emb)
        
        # Pre-allocate output tensors (more memory efficient than lists)
        d_color = torch.empty((N, 3), dtype=xyz.dtype, device=xyz.device)
        d_opacity = torch.empty((N, 1), dtype=xyz.dtype, device=xyz.device)
        
        for i in range(0, N, batch_size):
            end_idx = min(i + batch_size, N)
            xyz_batch = xyz[i:end_idx]
            time_batch = time_emb[i:end_idx]
            
            d_color_batch, d_opacity_batch = self.deform(xyz_batch, time_batch)
            
            # Write directly to pre-allocated tensors (no list accumulation)
            d_color[i:end_idx] = d_color_batch
            d_opacity[i:end_idx] = d_opacity_batch
            
            # Free batch tensors immediately
            del d_color_batch, d_opacity_batch
            
            # Clear cache between batches to reduce fragmentation
            if (i + batch_size) < N:
                torch.cuda.empty_cache()
        
        return d_color, d_opacity

    def train_setting(self, training_args):
        params = [
            {'params': list(self.deform.parameters()),
             'lr': training_args.position_lr_init * self.spatial_lr_scale,
             "name": "deform"}
        ]
        self.optimizer = torch.optim.Adam(params, lr=0.0, eps=1e-15)
        self.deform_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init * self.spatial_lr_scale,
                                                       lr_final=training_args.position_lr_final,
                                                       lr_delay_mult=training_args.position_lr_delay_mult,
                                                       max_steps=training_args.deform_lr_max_steps)

    def save_weights(self, output_path):
        torch.save(self.deform.state_dict(), os.path.join(output_path, 'deform.pth'))

    def load_weights(self, output_path):
        weights_path = os.path.join(output_path, "deform.pth")
        self.deform.load_state_dict(torch.load(weights_path))

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "deform":
                lr = self.deform_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr
