import torch
import torch.nn as nn

from models.cformer import CFormer
from models.pformer import PFormer
from models.mstf import MSTF
from models.regression_head import RegressionHead


class FormerPoseModel(nn.Module):
    """
    Full FormerPose backbone:
      - CFormer: RGB transformer branch
      - PFormer: point transformer branch
      - MSTF: multi-scale fusion transformer
      - RegressionHead: pose regression (rotation+translation)
    """
    def __init__(self, base_dim=32, out_dim=256, mstf_layers=1, mstf_heads=8):
        super().__init__()
        # RGB branch (produces 3 levels: [B,196,base_dim], [B,49,base_dim*2], [B,16,base_dim*4])
        self.cformer = CFormer(base_dim=base_dim)

        # Point cloud branch (produces 4 levels: p1..p4). If your PFormer default base differs, adjust.
        self.pformer = PFormer(base_dim=base_dim)

        # Fusion - ensure arg names match MSTF constructor
        self.mstf = MSTF(
            c_dims=[base_dim, base_dim * 2, base_dim * 4],
            p_dims=[base_dim, base_dim * 2, base_dim * 4, base_dim * 8],
            out_dim=out_dim,
            num_layers=mstf_layers,
            num_heads=mstf_heads,
        )

        # Regression head expects a per-sample vector (e.g. pooled). It should output rot6 [B,6] and trans [B,3]
        self.head = RegressionHead(in_dim=out_dim)

    def forward(self, rgb, points):
        """
        rgb:    [B, 3, H, W]
        points: [B, N, 3]
        returns: rot6 [B,6], trans [B,3]
        """
        # extract features (lists)
        c_feats = self.cformer(rgb)     # list: [s1, s2, s3]
        p_feats = self.pformer(points)  # list: [p1, p2, p3, p4]
        

        # fuse -> returns [B, N_total, out_dim]
        fused = self.mstf(c_feats, p_feats)  # [B, ~2300, out_dim]

        # global pool tokens into single vector per sample (you can replace with attention pooling)
        pooled = fused.mean(dim=1)  # [B, out_dim]

        # regress pose
        rot6, trans = self.head(pooled)
        return rot6, trans


if __name__ == "__main__":
    # quick sanity check
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B = 2
    rgb = torch.randn(B, 3, 224, 224, device=device)
    pts = torch.randn(B, 1024, 3, device=device)

    model = FormerPoseModel(base_dim=32, out_dim=256).to(device)
    rot6, trans = model(rgb, pts)
    print("rot6 shape:", rot6.shape)   # [B,6]
    print("trans shape:", trans.shape) # [B,3]
