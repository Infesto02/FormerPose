import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

# -----------------------
# Helpers / building blocks
# -----------------------
class PatchEmbed(nn.Module):
    """Simple patch embed: conv with kernel=patch_size, stride=patch_size -->
       output grid (for 224, patch_size=16 => 14x14)"""
    def __init__(self, in_ch=3, out_ch=32, patch_size=16):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x):
        # x: [B,3,H,W]
        x = self.proj(x)                 # [B, C, H_p, W_p]
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2) # [B, N, C]
        x = self.norm(x)
        return x, H, W  # tokens, height, width


class MRSA(nn.Module):
    """
    Multi-Resolution Self-Attention (simplified & robust).
    Queries at full token resolution (H,W) and Keys/Values computed from a
    downsampled spatial map (adaptive pooling), giving cross-resolution attention.
    DropKey implemented by dropout on keys (training only).
    """
    def __init__(self, dim: int, num_heads: int = 4, key_downsample: int = 2, dropkey: float = 0.1):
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
        self.dropkey = nn.Dropout(dropkey)

    def forward(self, x_tokens: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        x_tokens: [B, N, C] where N = H*W
        H,W: spatial dims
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

        # apply DropKey (dropout on k)
        k = self.dropkey(k)

        # reshape for multi-head
        qh = q.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, heads, N, hd]
        kh = k.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, heads, M, hd]
        vh = v.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, heads, M, hd]

        attn = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale  # [B, heads, N, M]
        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, vh)  # [B, heads, N, hd]
        out = out.permute(0, 2, 1, 3).contiguous().view(B, N, C)  # [B, N, C]
        out = self.proj(out)
        return out


class MBFFN(nn.Module):
    """
    Multi-Branch Feed-Forward Network (MBFFN)
    Two 1D conv branches (kernel 3 and 5) across the token dimension, concat, MLP
    """
    def __init__(self, dim: int, hidden_dim: int = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = dim * 2
        # conv1d expects (B, C, N)
        self.conv3 = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(dim, dim, kernel_size=5, padding=2)
        self.mlp = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C]
        x_t = x.transpose(1, 2)  # [B, C, N]
        a = self.conv3(x_t)
        b = self.conv5(x_t)
        cat = torch.cat([a, b], dim=1).transpose(1, 2)  # [B, N, 2C]
        out = self.mlp(cat)                               # [B, N, C]
        out = out + x
        out = self.norm(out)
        return out


class CFormerStage(nn.Module):
    """
    One stage of CFormer:
      - Input tokens (spatial dims H_in x W_in)
      - Apply linear embed -> MRSA -> MBFFN
      - Return tokens at stage spatial resolution (H_out x W_out)
    Note: We'll produce the specified out resolution by adaptive pooling in the parent.
    """
    def __init__(self, in_ch: int, out_ch: int, heads=4, key_downsample=2, dropkey=0.1):
        super().__init__()
        self.embed = nn.Linear(in_ch, out_ch)  # per-token channel expansion
        self.mrsa = MRSA(out_ch, num_heads=heads, key_downsample=key_downsample, dropkey=dropkey)
        self.mbffn = MBFFN(out_ch)
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, tokens: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        tokens: [B, N_in, C_in] where N_in == H*W
        returns: tokens [B, N_out, C_out] (N_out corresponds to current height*width after pooling done by parent)
        """
        x = self.embed(tokens)  # [B, N_in, C_out]
        x = x + self.mrsa(x, H, W)
        x = self.mbffn(x)
        x = self.norm(x)
        return x


# -----------------------
# Full CFormer
# -----------------------
class CFormer(nn.Module):
    """
    Minimal CFormer: patch embed -> three transformer stages -> multi-scale tokens.

    Returns: [s1, s2, s3] with sizes:
      s1: [B, 14*14=196, base_dim]
      s2: [B, 7*7=49, base_dim*2]
      s3: [B, 4*4=16, base_dim*4]

    (For img_size=224; these output shapes are what downstream expects.)
    """
    def __init__(self, img_size: int = 224, in_ch: int = 3, base_dim: int = 32):
        super().__init__()
        assert img_size % 16 == 0, "img_size should be divisible by 16 for patching"
        self.img_size = img_size
        self.base_dim = base_dim

        # patch embed -> 14 x 14 tokens for 224 (patch_size=16)
        self.patch = PatchEmbed(in_ch=in_ch, out_ch=base_dim, patch_size=16)

        # stage1: keep base_dim channels, operate at 14x14
        self.stage1 = CFormerStage(in_ch=base_dim, out_ch=base_dim, heads=4, key_downsample=2, dropkey=0.1)

        # convs to prepare feature maps for later stages (channel increase)
        self.to_stage2_conv = nn.Conv2d(base_dim, base_dim * 2, kernel_size=1)
        self.stage2 = CFormerStage(in_ch=base_dim * 2, out_ch=base_dim * 2, heads=4, key_downsample=2, dropkey=0.1)

        self.to_stage3_conv = nn.Conv2d(base_dim * 2, base_dim * 4, kernel_size=1)
        self.stage3 = CFormerStage(in_ch=base_dim * 4, out_ch=base_dim * 4, heads=8, key_downsample=1, dropkey=0.1)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        x: [B, 3, H, W]  (H=W=img_size)
        returns list of 3 token tensors.
        """
        B = x.shape[0]

        # patch embed -> tokens for stage1
        t, H1, W1 = self.patch(x)  # t: [B, N1, C1], H1*W1 = N1  (e.g., 14x14)
        # stage1 uses tokens at H1xW1
        s1 = self.stage1(t, H1, W1)  # [B, N1, C1] (unchanged spatially)

        # prepare img feature for stage2:
        s1_img = s1.transpose(1, 2).reshape(B, self.base_dim, H1, W1)  # [B, C1, H1, W1]
        s2_img = self.to_stage2_conv(s1_img)                           # [B, C2, H1, W1]
        # adaptive pool to target (7,7)
        s2_img_p = F.adaptive_avg_pool2d(s2_img, output_size=(7, 7))    # [B, C2, 7, 7]
        N2 = 7 * 7
        s2_tokens = s2_img_p.flatten(2).transpose(1, 2)                 # [B, N2, C2]
        s2 = self.stage2(s2_tokens, 7, 7)                              # [B, N2, C2]

        # stage3 prepare
        s2_img_back = s2.transpose(1, 2).reshape(B, self.base_dim * 2, 7, 7)  # [B, C2, 7,7]
        s3_img = self.to_stage3_conv(s2_img_back)                            # [B, C3, 7,7]
        s3_img_p = F.adaptive_avg_pool2d(s3_img, output_size=(4, 4))          # [B, C3, 4, 4]
        N3 = 4 * 4
        s3_tokens = s3_img_p.flatten(2).transpose(1, 2)                       # [B, N3, C3]
        s3 = self.stage3(s3_tokens, 4, 4)                                      # [B, N3, C3]

        return [s1, s2, s3]
