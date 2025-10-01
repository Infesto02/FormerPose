# models/pformer.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class RelPosBias(nn.Module):
    """
    Relative position bias for point transformer.
    Implemented as a small MLP on relative coords (dx,dy,dz).
    """
    def __init__(self, in_ch=3, hidden=64, out_ch=1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_ch, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_ch)
        )

    def forward(self, rel_coords):
        # rel_coords: [B, N, N, 3]
        B, N, _, C = rel_coords.shape
        x = rel_coords.view(B * N * N, C)
        out = self.mlp(x)
        return out.view(B, N, N, -1)  # [B, N, N, out_ch]


class PointAttention(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = RelPosBias(in_ch=3, hidden=dim, out_ch=1)

    def forward(self, x, coords):
        """
        x: [B, N, C]
        coords: [B, N, 3]
        """
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # [B, N, heads, hd]

        q = q.permute(0, 2, 1, 3)  # [B, heads, N, hd]
        k = k.permute(0, 2, 1, 3)  # [B, heads, N, hd]
        v = v.permute(0, 2, 1, 3)  # [B, heads, N, hd]

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, heads, N, N]

        # relative bias
        rel = coords.unsqueeze(2) - coords.unsqueeze(1)  # [B, N, N, 3]
        bias = self.rel_bias(rel).squeeze(-1)            # [B, N, N]
        attn = attn + bias.unsqueeze(1)                  # broadcast to heads

        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)  # [B, heads, N, hd]
        out = out.permute(0, 2, 1, 3).reshape(B, N, C)  # [B, N, C]
        out = self.proj(out)
        return out


class PFormerLayer(nn.Module):
    def __init__(self, dim, heads=4, mlp_ratio=2.0):
        super().__init__()
        self.attn = PointAttention(dim, num_heads=heads)
        self.norm1 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, coords):
        x = x + self.attn(self.norm1(x), coords)
        x = x + self.mlp(self.norm2(x))
        return x


class PFormer(nn.Module):
    """
    Point Transformer branch.

    Produces multi-scale outputs. Implementation notes:
    - base_dim: embedding dim for stage1
    - depths: list/tuple specifying number of layers per stage
    """
    def __init__(self, in_ch=3, base_dim=32, depths=(1,1,1,1)):
        super().__init__()

        # channel progression per stage
        self.dims = [base_dim, base_dim * 2, base_dim * 4, base_dim * 8]
        self.depths = list(depths)
        assert len(self.depths) == len(self.dims), "depths length must match number of stages"

        # initial embed from 3D coords to first dim
        self.embed = nn.Linear(in_ch, self.dims[0])

        # stages: lists of layers
        self.stages = nn.ModuleList()
        for i, (dim, nblk) in enumerate(zip(self.dims, self.depths)):
            blocks = nn.ModuleList([PFormerLayer(dim, heads=4) for _ in range(nblk)])
            self.stages.append(blocks)

        # projection layers between stages (if channel up needed)
        self.projs = nn.ModuleList()
        for i in range(len(self.dims) - 1):
            self.projs.append(nn.Linear(self.dims[i], self.dims[i+1]))

    def forward(self, points):
        """
        points: [B, N, 3]
        returns: list of stage outputs [s1, s2, s3, s4] where each s_i is [B, Ni, Ci]
        (Here Ni remains N — we don't spatially subsample inside PFormer; you may change to FPS pooling if desired.)
        """
        B, N, _ = points.shape
        coords = points  # world/camera coordinates used for relative bias

        x = self.embed(points)  # [B, N, C1]
        outs = []
        for i, blocks in enumerate(self.stages):
            for blk in blocks:
                x = blk(x, coords)
            outs.append(x)
            if i < len(self.projs):
                x = self.projs[i](x)  # channel up for next stage

        return outs  # length == len(self.dims)
