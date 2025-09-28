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
    def __init__(self, base_dim=32, out_dim=256):
        super().__init__()
        # RGB branch
        self.cformer = CFormer(base_dim=base_dim)

        # Point cloud branch
        self.pformer = PFormer(base_dim=base_dim)

        # Fusion
        self.mstf = MSTF(
            c_dims=[base_dim, base_dim * 2, base_dim * 4],
            p_dims=[base_dim, base_dim * 2, base_dim * 4, base_dim * 8],
            out_dim=out_dim,
            nhead=8,
            nlayers=1,
        )

        # Regression head
        self.head = RegressionHead(in_dim=out_dim)

    def forward(self, rgb, points):
        """
        rgb:    [B, 3, H, W]
        points: [B, N, 3]
        returns: rot6 [B,6], trans [B,3]
        """
        # extract features
        c_feats = self.cformer(rgb)     # [s1, s2, s3]
        p_feats = self.pformer(points)  # [p1, p2, p3, p4]

        # fuse
        fused = self.mstf(c_feats, p_feats)  # [B, ~2300, 256]

        # regress pose
        rot6, trans = self.head(fused)
        return rot6, trans


if __name__ == "__main__":
    # quick sanity check
    B = 2
    rgb = torch.randn(B, 3, 224, 224)
    pts = torch.randn(B, 1024, 3)

    model = FormerPoseModel(base_dim=32, out_dim=256)
    rot6, trans = model(rgb, pts)
    print("rot6 shape:", rot6.shape)   # [B,6]
    print("trans shape:", trans.shape) # [B,3]
