import torch
import torch.nn.functional as F


def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """
    Convert 6D rotation representation to a valid 3x3 rotation matrix.
    Ref: Zhou et al., "On the Continuity of Rotation Representations in Neural Networks" (CVPR 2019).
    Args:
        rot6d: [B, 6] tensor
    Returns:
        R: [B, 3, 3] tensor (orthonormal rotation matrix)
    """
    B = rot6d.size(0)
    a1 = rot6d[:, 0:3]
    a2 = rot6d[:, 3:6]

    b1 = F.normalize(a1, dim=1)
    b2 = a2 - (b1 * a2).sum(dim=1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=1)
    b3 = torch.cross(b1, b2, dim=1)

    R = torch.stack([b1, b2, b3], dim=-1)  # [B,3,3]
    return R


def geodesic_loss(pred_R: torch.Tensor, gt_R: torch.Tensor) -> torch.Tensor:
    """
    Geodesic loss between two rotation matrices.
    Args:
        pred_R: [B,3,3]
        gt_R:   [B,3,3]
    Returns:
        scalar tensor
    """
    m = torch.bmm(gt_R.transpose(1, 2), pred_R)  # [B,3,3]
    cos_theta = (torch.diagonal(m, dim1=-2, dim2=-1).sum(-1) - 1) / 2
    cos_theta = torch.clamp(cos_theta, -1 + 1e-6, 1 - 1e-6)
    theta = torch.acos(cos_theta)
    return theta.mean()


def pose_loss(pred_rot6, pred_trans, gt_R, gt_t, w_rot=1.0, w_trans=1.0):
    """
    Pose loss = geodesic rotation loss + L2 translation loss.
    Args:
        pred_rot6:  [B,6] predicted 6D rotation
        pred_trans: [B,3] predicted translation
        gt_R:       [B,3,3] ground truth rotation
        gt_t:       [B,3] or [B,1,3] ground truth translation
    """
    # --- Rotation loss ---
    pred_R = rot6d_to_matrix(pred_rot6)  # [B,3,3]
    rot_loss = geodesic_loss(pred_R, gt_R)

    # --- Translation loss ---
    gt_t = gt_t.view(gt_t.size(0), -1)          # [B,3]
    pred_trans = pred_trans.view(pred_trans.size(0), -1)  # [B,3]
    trans_loss = F.mse_loss(pred_trans, gt_t)

    return w_rot * rot_loss + w_trans * trans_loss
