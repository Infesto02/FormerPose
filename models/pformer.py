import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

# -----------------------
# Relative position bias MLP
# -----------------------
class RelPosBias(nn.Module):
    def __init__(self, in_dim=3, hidden=32, out_dim=1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )

    def forward(self, p_i, p_j):
        # p_i, p_j: [B, N, 3]
        diff = p_i.unsqueeze(2) - p_j.unsqueeze(1)  # [B, N, N, 3]
        norm = torch.norm(diff, dim=-1, keepdim=True) + 1e-6
        dirn = diff / norm
        bias = self.mlp(dirn)  # [B, N, N, 1]
        return bias.squeeze(-1)  # [B, N, N]


# -----------------------
# Point Transformer block
# -----------------------
class PointTransformerBlock(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = RelPosBias(in_dim=3, hidden=32, out_dim=heads)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim)
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, pts):
        """
        x: [B, N, C]
        pts: [B, N, 3] (xyz positions)
        """
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each: [B, heads, N, head_dim]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, heads, N, N]

        # add relative bias
        bias = self.rel_bias(pts, pts)  # [B, N, N, heads?] we made out_dim=heads
        bias = bias.permute(0, 3, 1, 2) if bias.dim() == 4 else bias.unsqueeze(1)
        attn = attn + bias

        attn = F.softmax(attn, dim=-1)
        out = attn @ v  # [B, heads, N, head_dim]
        out = out.transpose(1, 2).reshape(B, N, C)

        out = self.proj(out)
        x = self.norm1(x + out)
        x = self.norm2(x + self.ffn(x))
        return x


# -----------------------
# PFormer
# -----------------------
class PFormer(nn.Module):
    def __init__(self, base_dim=32):
        super().__init__()
        self.embed = nn.Linear(3, base_dim)

        self.stage1 = PointTransformerBlock(base_dim, heads=4)
        self.stage2 = PointTransformerBlock(base_dim * 2, heads=4)
        self.stage3 = PointTransformerBlock(base_dim * 4, heads=8)
        self.stage4 = PointTransformerBlock(base_dim * 8, heads=8)

        self.proj2 = nn.Linear(base_dim, base_dim * 2)
        self.proj3 = nn.Linear(base_dim * 2, base_dim * 4)
        self.proj4 = nn.Linear(base_dim * 4, base_dim * 8)

    def forward(self, points: torch.Tensor) -> List[torch.Tensor]:
        """
        points: [B, N, 3]
        returns 4 scales: [B, 1024,32], [B,512,64], [B,256,128], [B,128,256]
        """
        B, N, _ = points.shape

        # initial embed
        x = self.embed(points)  # [B,N,base_dim]

        # stage1
        x1 = self.stage1(x, points)

        # downsample to 512
        idx = torch.randperm(N)[:N//2]
        pts2 = points[:, idx, :]
        x2_in = x1[:, idx, :]
        x2 = self.proj2(x2_in)
        x2 = self.stage2(x2, pts2)

        # downsample to 256
        idx = torch.randperm(N//2)[:N//4]
        pts3 = pts2[:, idx, :]
        x3_in = x2[:, idx, :]
        x3 = self.proj3(x3_in)
        x3 = self.stage3(x3, pts3)

        # downsample to 128
        idx = torch.randperm(N//4)[:N//8]
        pts4 = pts3[:, idx, :]
        x4_in = x3[:, idx, :]
        x4 = self.proj4(x4_in)
        x4 = self.stage4(x4, pts4)

        return [x1, x2, x3, x4]
