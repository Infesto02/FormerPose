import torch
import torch.nn as nn
import torch.nn.functional as F

class RegressionHead(nn.Module):
    """
    Simple regression head for pose.
    Takes fused tokens [B, N, C], does pooling + MLP,
    outputs rotation (6D) and translation (3D).
    """
    def __init__(self, in_dim=256, hidden=512):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.rot_out = nn.Linear(hidden, 6)   # 6D rotation representation
        self.trans_out = nn.Linear(hidden, 3) # translation

    def forward(self, tokens: torch.Tensor):
        # tokens: [B, N, C]
        # global average pooling across tokens
        x = tokens.mean(dim=1)  # [B, C]
        x = F.gelu(self.fc1(x))
        x = F.gelu(self.fc2(x))
        rot6 = self.rot_out(x)      # [B, 6]
        trans = self.trans_out(x)   # [B, 3]
        return rot6, trans
