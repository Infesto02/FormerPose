# utils/pose_utils.py
import torch
import torch.nn.functional as F

EPS = 1e-8

def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    # rot6d: [B,6]
    a1 = rot6d[:, 0:3]
    a2 = rot6d[:, 3:6]
    b1 = F.normalize(a1, dim=1)
    b2 = a2 - (b1 * a2).sum(dim=1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=1)
    b3 = torch.cross(b1, b2, dim=1)
    R = torch.stack([b1, b2, b3], dim=-1)  # [B,3,3]
    return R

def geodesic_loss(pred_R: torch.Tensor, gt_R: torch.Tensor) -> torch.Tensor:
    m = torch.bmm(gt_R.transpose(1,2), pred_R)  # [B,3,3]
    cos_theta = (torch.diagonal(m, dim1=-2, dim2=-1).sum(-1) - 1) / 2
    cos_theta = torch.clamp(cos_theta, -1 + 1e-6, 1 - 1e-6)
    theta = torch.acos(cos_theta)
    return theta.mean()

def transform_points(points: torch.Tensor, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    # points: [P,3] or [B,P,3]. R: [B,3,3], t: [B,3]
    if points.dim() == 2:
        P = points.shape[0]
        pts = points.unsqueeze(0).repeat(R.size(0), 1, 1)  # [B,P,3]
    else:
        pts = points
    return torch.bmm(pts, R.transpose(1,2)) + t.unsqueeze(1)  # [B,P,3]

def add_loss(model_points: torch.Tensor, pred_R: torch.Tensor, pred_t: torch.Tensor, gt_R: torch.Tensor, gt_t: torch.Tensor) -> torch.Tensor:
    """
    ADD loss (average distance) for non-symmetric objects.
    model_points: torch.Tensor [P,3] (float, CPU or same device)
    pred_R/pred_t/gt_R/gt_t: [B,...] tensors
    returns scalar loss (mean over batch)
    """
    # ensure device
    device = pred_R.device
    model_pts = model_points.to(device) if model_points.device != device else model_points
    B = pred_R.size(0)
    P = model_pts.size(0)

    # expand model points
    model_pts_exp = model_pts.unsqueeze(0).expand(B, P, 3)  # [B,P,3]
    pred_pts = torch.bmm(model_pts_exp, pred_R.transpose(1,2)) + pred_t.unsqueeze(1)
    gt_pts = torch.bmm(model_pts_exp, gt_R.transpose(1,2)) + gt_t.unsqueeze(1)
    dists = torch.norm(pred_pts - gt_pts, dim=2)  # [B,P]
    return dists.mean()

def add_s_loss(model_points: torch.Tensor, pred_R: torch.Tensor, pred_t: torch.Tensor, gt_R: torch.Tensor, gt_t: torch.Tensor, symmetries: torch.Tensor):
    """
    ADD-S: for symmetric objects. symmetries: a torch.Tensor [S,3] or [S,B,3]? 
    Simple implementation: compute nearest neighbor distance of predicted points to GT points.
    We'll compute: for each transformed pred_pts (B,P,3) compute pairwise distances to gt_pts and take min per point.
    """
    device = pred_R.device
    model_pts = model_points.to(device)
    B = pred_R.size(0)
    P = model_pts.size(0)
    model_pts_exp = model_pts.unsqueeze(0).expand(B, P, 3)
    pred_pts = torch.bmm(model_pts_exp, pred_R.transpose(1,2)) + pred_t.unsqueeze(1)  # [B,P,3]
    gt_pts = torch.bmm(model_pts_exp, gt_R.transpose(1,2)) + gt_t.unsqueeze(1)  # [B,P,3]
    # pairwise distances
    # pred_pts: [B,P,3], gt_pts: [B,P,3]
    pred_pts_flat = pred_pts.unsqueeze(2)  # [B,P,1,3]
    gt_pts_flat = gt_pts.unsqueeze(1)      # [B,1,P,3]
    dists = torch.norm(pred_pts_flat - gt_pts_flat, dim=-1)  # [B,P,P]
    mins = dists.min(dim=2)[0]  # [B,P] nearest gt for each pred point
    return mins.mean()

def combined_pose_loss(pred_rot6, pred_trans, gt_R, gt_t, model_points=None, w_rot=1.0, w_trans=1.0, w_add=1.0, use_add=False, symmetric=False):
    """
    Combined loss:
      - geodesic rotation loss
      - translation MSE (on centers)
      - optional ADD/ADD-S loss using CAD model points
    model_points: torch.Tensor [P,3] (must be provided if use_add=True)
    """
    pred_R = rot6d_to_matrix(pred_rot6)
    rot_loss = geodesic_loss(pred_R, gt_R) * w_rot

    gt_t_vec = gt_t.view(gt_t.size(0), -1)
    pred_t_vec = pred_trans.view(pred_trans.size(0), -1)
    trans_loss = F.mse_loss(pred_t_vec, gt_t_vec) * w_trans

    add_loss_val = 0.0
    if use_add:
        assert model_points is not None, "model_points required for ADD loss"
        if symmetric:
            add_loss_val = add_s_loss(model_points, pred_R, pred_t_vec, gt_R, gt_t_vec) * w_add
        else:
            add_loss_val = add_loss(model_points, pred_R, pred_t_vec, gt_R, gt_t_vec) * w_add

    return rot_loss + trans_loss + add_loss_val
