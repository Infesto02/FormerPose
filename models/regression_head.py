# models/regression_head.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class RegressionHead(nn.Module):
    """
    Regression head that maps a per-sample feature vector [B, C_in] to:
      - rot6: [B, 6]  (6D rotation representation)
      - trans: [B, 3]

    This implementation is robust: if the input feature size observed at runtime
    differs from the head's configured `in_dim`, `ensure_in_dim` will re-create
    the linear layers to match the new size. That lets training continue while
    we debug upstream shape mismatches.
    """
    def __init__(self, in_dim: int = 256, hidden: int = 512):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        # initialize layers
        self._build_layers()

    def _build_layers(self):
        # build fc layers according to current self.in_dim and self.hidden
        self.fc1 = nn.Linear(self.in_dim, self.hidden)
        self.fc2 = nn.Linear(self.hidden, self.hidden)
        self.rot_out = nn.Linear(self.hidden, 6)
        self.trans_out = nn.Linear(self.hidden, 3)

        # small init
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.xavier_uniform_(self.rot_out.weight)
        nn.init.zeros_(self.rot_out.bias)
        nn.init.xavier_uniform_(self.trans_out.weight)
        nn.init.zeros_(self.trans_out.bias)

    def ensure_in_dim(self, in_dim):
        """
        If the provided in_dim differs from current, rebuild the internal layers.
        Call this in forward before using the head if upstream dimension might vary.
        """
        if in_dim != self.in_dim:
            self.in_dim = int(in_dim)
            self._build_layers()
            # If model is on GPU, move new params to same device
            device = next(self.parameters()).device if any(p.requires_grad for p in self.parameters()) else None
            if device is not None:
                self.to(device)

    def forward(self, x):
        """
        x: either [B, C] (pooled vector) or [B, N, C] (tokens). If tokens are passed,
        we global-average-pool them into [B, C].
        """
        # Turn token sequence into pooled vector if needed
        if x.dim() == 3:
            x = x.mean(dim=1)  # [B, C]
        if x.dim() != 2:
            raise ValueError(f"RegressionHead expected 2D tensor [B,C], got shape {x.shape}")

        # Ensure layers match input dim
        self.ensure_in_dim(x.size(1))

        x = F.gelu(self.fc1(x))
        x = F.gelu(self.fc2(x))

        rot6 = self.rot_out(x)
        trans = self.trans_out(x)
        return rot6, trans
