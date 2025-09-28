import torch
import torch.nn as nn
from typing import List

class MSTF(nn.Module):
    """
    Multi-Scale Transformer Fusion (fixed version).
    Projects each branch feature to out_dim before concatenation.
    """
    def __init__(self, c_dims: List[int], p_dims: List[int], out_dim: int = 256, nhead: int = 8, nlayers: int = 1):
        super().__init__()
        assert len(c_dims) == 3
        assert len(p_dims) == 4

        self.out_dim = out_dim

        # independent projections for each input branch
        self.c_projs = nn.ModuleList([nn.Linear(c, out_dim) for c in c_dims])
        self.p_projs = nn.ModuleList([nn.Linear(p, out_dim) for p in p_dims])

        # transformer encoders (one per scale)
        encoder_layer = lambda: nn.TransformerEncoderLayer(d_model=out_dim, nhead=nhead, batch_first=True)
        self.encoders = nn.ModuleList([nn.TransformerEncoder(encoder_layer(), nlayers) for _ in range(4)])

        self.norm = nn.LayerNorm(out_dim)

    def forward(self, c_feats: List[torch.Tensor], p_feats: List[torch.Tensor]) -> torch.Tensor:
        """
        c_feats: [s1 (B,N1,C1), s2 (B,N2,C2), s3 (B,N3,C3)]
        p_feats: [p1 (B,M1,P1), p2 (B,M2,P2), p3 (B,M3,P3), p4 (B,M4,P4)]
        returns: fused_all [B, total_tokens, out_dim]
        """
        fused_scales = []

        # fuse stage 1..3
        for i in range(3):
            c_proj = self.c_projs[i](c_feats[i])  # [B, Nc, out_dim]
            p_proj = self.p_projs[i](p_feats[i])  # [B, Np, out_dim]
            seq = torch.cat([c_proj, p_proj], dim=1)  # concat tokens
            seq = self.encoders[i](seq)
            fused_scales.append(self.norm(seq))

        # fuse stage 4 (p4 + replicated global c3)
        p4_proj = self.p_projs[3](p_feats[3])  # [B, Np4, out_dim]
        c3_global = c_feats[2].mean(dim=1, keepdim=True)  # [B,1,C3]
        c3_proj = self.c_projs[2](c3_global)             # [B,1,out_dim]
        c3_repl = c3_proj.repeat(1, p4_proj.shape[1], 1) # [B,Np4,out_dim]

        seq4 = torch.cat([p4_proj, c3_repl], dim=1)
        seq4 = self.encoder4(seq4)
        fused_scales.append(self.norm(seq4))

        fused_all = torch.cat(fused_scales, dim=1)
        return fused_all

    @property
    def encoder4(self):
        return self.encoders[3]
