# models/cformer.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

# -----------------------
# Helpers / building blocks
# -----------------------

class PatchEmbed(nn.Module):
    """
    Patch embedding using conv (kernel=patch_size, stride=patch_size).
    Returns tokens [B, N, C] and spatial H,W for the patch grid.
    """
    def __init__(self, in_ch=3, out_ch=32, patch_size=16):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x):
        # x: [B, 3, H, W]
        x = self.proj(x)                 # [B, C, H_p, W_p]
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2) # [B, N, C]
        x = self.norm(x)
        return x, H, W  # tokens, height, width


class DropKey(nn.Module):
    """
    DropKey: stochastic masking of some key tokens (by index).
    This drops whole key tokens (and their corresponding values) before attention.
    Use .set_prob(p) to change probability during training (for scheduling).
    """
    def __init__(self, prob: float = 0.0):
        super().__init__()
        self.prob = prob

    def set_prob(self, p: float):
        self.prob = float(p)

    def forward(self, k: torch.Tensor):
        # k: [B, M, C]
        if not self.training or self.prob <= 0.0:
            return k
        B, M, C = k.shape
        # For each sample, randomly drop approx prob*M keys: create mask on M
        # We'll create a mask per-batch of shape [B, M] -> expand to k
        keep_prob = 1.0 - self.prob
        mask = (torch.rand(B, M, device=k.device) < keep_prob).float().unsqueeze(-1)  # [B, M, 1]
        # Avoid zeroing all keys: ensure at least 1 key kept per sample
        # If a row has all zeros, set one index to 1
        row_sums = mask.squeeze(-1).sum(dim=1)
        zero_rows = (row_sums == 0).nonzero(as_tuple=False).squeeze(-1)
        if zero_rows.numel() > 0:
            for r in zero_rows.tolist():
                idx = torch.randint(0, M, (1,), device=k.device).item()
                mask[r, idx, 0] = 1.0
        return k * mask


class MRSA(nn.Module):
    """
    Multi-Resolution Self-Attention (MRSA) with downsampled K/V and local depthwise conv refinement.
    - Queries at full token resolution (H*W).
    - Keys/Values computed from adaptively pooled spatial map (kH,kW).
    - DropKey: stochastic removal of some key tokens (implemented above).
    - Local depthwise conv: applied to attention output after projection to restore locality.
    """
    def __init__(self, dim: int, num_heads: int = 4, key_downsample: int = 2, dropkey_prob: float = 0.0, local_conv_kernel: int = 5):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.key_downsample = max(1, int(key_downsample))
        self.dropkey = DropKey(dropkey_prob)

        # local conv: depthwise conv applied on spatial map reconstructed from tokens
        # We'll perform this by reshaping the projected attention output into [B, C, H, W],
        # applying depthwise conv, then flattening back.
        pad = local_conv_kernel // 2
        self.local_depthwise = nn.Conv2d(dim, dim, kernel_size=local_conv_kernel, padding=pad, groups=dim)
        self.local_norm = nn.LayerNorm(dim)

    def set_dropkey_prob(self, p: float):
        self.dropkey.set_prob(p)

    def forward(self, x_tokens: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        x_tokens: [B, N, C] where N = H*W
        returns: [B, N, C]
        """
        B, N, C = x_tokens.shape
        q = self.q(x_tokens)  # [B, N, C]

        # rebuild spatial feature map to downsample keys/vals adaptively
        x_img = x_tokens.transpose(1, 2).reshape(B, C, H, W)  # [B, C, H, W]

        # compute target size for K/V
        kH = max(1, H // self.key_downsample)
        kW = max(1, W // self.key_downsample)

        # adaptive pool to get smaller K/V map
        x_small = F.adaptive_avg_pool2d(x_img, output_size=(kH, kW))  # [B, C, kH, kW]
        Ks = x_small.flatten(2).transpose(1, 2)  # [B, M, C] where M = kH*kW

        kv = self.kv(Ks).chunk(2, dim=-1)
        k, v = kv[0], kv[1]  # [B, M, C]

        # apply DropKey (stochastic masking of some key tokens)
        k = self.dropkey(k)

        # reshape for multi-head
        qh = q.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, heads, N, hd]
        kh = k.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, heads, M, hd]
        vh = v.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, heads, M, hd]

        attn = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale  # [B, heads, N, M]
        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, vh)  # [B, heads, N, hd]
        out = out.permute(0, 2, 1, 3).contiguous().view(B, N, C)  # [B, N, C]
        out = self.proj(out)  # [B, N, C]

        # Local depthwise conv: reconstruct spatial grid, apply depthwise conv, add residual, norm
        out_img = out.transpose(1, 2).reshape(B, C, H, W)  # [B, C, H, W]
        local = self.local_depthwise(out_img)  # [B, C, H, W]
        local = local.flatten(2).transpose(1, 2)  # [B, N, C]
        out = out + local
        out = self.local_norm(out)
        return out


class MBFFN(nn.Module):
    """
    Multi-Branch Feed-Forward Network (MBFFN) implemented with 2D depthwise conv branches.
    The idea: operate on a spatial map (B, C, H, W), apply depthwise convs (3x3 and 5x5),
    then flatten back to tokens, run MLP to mix branches and project back to dim.
    """
    def __init__(self, dim: int, hidden_dim: int = None, H:int=None, W:int=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = dim * 2
        self.dim = dim
        # depthwise conv branches (operate on [B, C, H, W])
        self.dw3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.dw5 = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
        # pointwise conv to fuse branch outputs (we'll concat channels so input to mlp is 2*dim)
        self.pointwise = nn.Conv2d(dim * 2, dim, kernel_size=1)
        # MLP on per-token channels (after flatten)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        # x: [B, N, C]
        B, N, C = x.shape
        x_img = x.transpose(1, 2).reshape(B, C, H, W)  # [B, C, H, W]
        a = self.dw3(x_img)  # [B, C, H, W]
        b = self.dw5(x_img)  # [B, C, H, W]
        cat = torch.cat([a, b], dim=1)  # [B, 2C, H, W]
        fused = self.pointwise(cat)  # [B, C, H, W]
        # flatten back to tokens
        fused_t = fused.flatten(2).transpose(1, 2)  # [B, N, C]
        # mlp per token
        out = self.mlp(fused_t)  # [B, N, C]
        out = out + x
        out = self.norm(out)
        return out


class CFormerBlock(nn.Module):
    """
    A block: MRSA -> residual -> MBFFN -> residual.
    """
    def __init__(self, dim, heads=4, key_downsample=2, dropkey_prob=0.0, local_conv_kernel=5, H=None, W=None):
        super().__init__()
        self.mrsa = MRSA(dim, num_heads=heads, key_downsample=key_downsample, dropkey_prob=dropkey_prob, local_conv_kernel=local_conv_kernel)
        self.mbffn = MBFFN(dim, H=H, W=W)

    def forward(self, tokens: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = tokens
        x = x + self.mrsa(x, H, W)
        x = self.mbffn(x, H, W)
        return x


class CFormerStage(nn.Module):
    """
    One stage containing repeated CFormerBlock(s).
    in_ch -> out_ch channel projection performed before stage blocks (embedding).
    """
    def __init__(self, in_ch: int, out_ch: int, num_blocks: int = 1, heads=4, key_downsample=2, dropkey_prob=0.0, local_conv_kernel=5):
        super().__init__()
        self.to_out = nn.Linear(in_ch, out_ch) if in_ch != out_ch else nn.Identity()
        self.blocks = nn.ModuleList([
            CFormerBlock(out_ch, heads=heads, key_downsample=key_downsample, dropkey_prob=dropkey_prob, local_conv_kernel=local_conv_kernel)
            for _ in range(num_blocks)
        ])
        self.norm = nn.LayerNorm(out_ch)

    def set_dropkey_prob(self, p: float):
        for b in self.blocks:
            b.mrsa.set_dropkey_prob(p)

    def forward(self, tokens: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = self.to_out(tokens)  # [B, N, out_ch]
        for b in self.blocks:
            x = b(x, H, W)
        x = self.norm(x)
        return x


# -----------------------
# Full CFormer
# -----------------------
class CFormer(nn.Module):
    """
    CFormer that produces three multi-scale token outputs.
    Params:
      img_size: input image size (assumed square)
      base_dim: channel for stage1 (stage2=base_dim*2, stage3=base_dim*4)
      sdepths: tuple specifying number of blocks per stage, e.g. (2,2,2)
    """
    def __init__(self, img_size: int = 224, in_ch: int = 3, base_dim: int = 32, sdepths=(1,1,1), dropkey_init=0.0):
        super().__init__()
        assert img_size % 16 == 0, "img_size divisible by 16"
        self.img_size = img_size
        self.base_dim = base_dim
        self.sdepths = sdepths

        # patch embed
        self.patch = PatchEmbed(in_ch=in_ch, out_ch=base_dim, patch_size=16)

        # optional learned positional embeddings for tokens at stage1 (N=14*14)
        N1 = (img_size // 16) * (img_size // 16)
        self.pos_emb1 = nn.Parameter(torch.zeros(1, N1, base_dim), requires_grad=True)

        # stage1
        self.stage1 = CFormerStage(in_ch=base_dim, out_ch=base_dim, num_blocks=sdepths[0], heads=4, key_downsample=2, dropkey_prob=dropkey_init)

        # stage2 convs and blocks
        self.to_stage2_conv = nn.Conv2d(base_dim, base_dim * 2, kernel_size=1)
        self.stage2 = CFormerStage(in_ch=base_dim * 2, out_ch=base_dim * 2, num_blocks=sdepths[1], heads=4, key_downsample=2, dropkey_prob=dropkey_init)

        # stage3 convs and blocks
        self.to_stage3_conv = nn.Conv2d(base_dim * 2, base_dim * 4, kernel_size=1)
        self.stage3 = CFormerStage(in_ch=base_dim * 4, out_ch=base_dim * 4, num_blocks=sdepths[2], heads=8, key_downsample=1, dropkey_prob=dropkey_init)

        # initialize pos emb small
        nn.init.trunc_normal_(self.pos_emb1, std=0.02)

    def set_dropkey_prob(self, p: float):
        self.stage1.set_dropkey_prob(p)
        self.stage2.set_dropkey_prob(p)
        self.stage3.set_dropkey_prob(p)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        x: [B, 3, H, W]
        returns: [s1, s2, s3]
        """
        B = x.shape[0]

        # patch embed -> tokens for stage1
        t, H1, W1 = self.patch(x)  # [B, N1, C1]
        # add pos emb (broadcast)
        t = t + self.pos_emb1

        # stage1
        s1 = self.stage1(t, H1, W1)  # [B, N1, C1]

        # prepare for stage2: map tokens -> image -> conv -> pool -> tokens
        s1_img = s1.transpose(1, 2).reshape(B, self.base_dim, H1, W1)  # [B, C1, H1, W1]
        s2_img = self.to_stage2_conv(s1_img)                           # [B, C2, H1, W1]
        s2_img_p = F.adaptive_avg_pool2d(s2_img, output_size=(7, 7))    # [B, C2, 7, 7]
        N2 = 7 * 7
        s2_tokens = s2_img_p.flatten(2).transpose(1, 2)                 # [B, N2, C2]
        s2 = self.stage2(s2_tokens, 7, 7)                              # [B, N2, C2]

        # stage3
        s2_img_back = s2.transpose(1, 2).reshape(B, self.base_dim * 2, 7, 7)
        s3_img = self.to_stage3_conv(s2_img_back)
        s3_img_p = F.adaptive_avg_pool2d(s3_img, output_size=(4, 4))
        N3 = 4 * 4
        s3_tokens = s3_img_p.flatten(2).transpose(1, 2)
        s3 = self.stage3(s3_tokens, 4, 4)

        return [s1, s2, s3]
