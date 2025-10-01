# models/mstf.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class MSTF(nn.Module):
    """
    Multi-Scale Token Fusion.
    Takes [s1,s2,s3] from CFormer and [p1,p2,p3,p4] from PFormer.
    Projects them to same dim and fuses with transformer encoder.
    """
    def __init__(self, c_dims=[32,64,128], p_dims=[64,128,256,512], out_dim=256, num_layers=3, num_heads=8):
        super().__init__()
        self.c_projs = nn.ModuleList([nn.Linear(d, out_dim) for d in c_dims])
        self.p_projs = nn.ModuleList([nn.Linear(d, out_dim) for d in p_dims])
        encoder_layer = nn.TransformerEncoderLayer(out_dim, num_heads, dim_feedforward=out_dim*4, batch_first=True)
        self.encoders = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, c_feats, p_feats):
        """
        c_feats: list of 3 tensors [B,Nc_i,Ci]
        p_feats: list of 4 tensors [B,Np_i,Pi]
        """
        B = c_feats[0].shape[0]
        proj_c = [proj(f) for proj,f in zip(self.c_projs, c_feats)]
        proj_p = [proj(f) for proj,f in zip(self.p_projs, p_feats)]
        seq = torch.cat(proj_c + proj_p, dim=1)  # [B, Nc+Np, out_dim]
        fused = self.encoders(seq)
        fused = self.norm(fused)
        return fused  # [B, Ntot, out_dim]
