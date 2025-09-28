import torch
from models.mstf import MSTF

c1 = torch.randn(2, 196, 32)
c2 = torch.randn(2, 49, 64)
c3 = torch.randn(2, 16, 128)

p1 = torch.randn(2, 1024, 32)
p2 = torch.randn(2, 512, 64)
p3 = torch.randn(2, 256, 128)
p4 = torch.randn(2, 128, 256)

m = MSTF(c_dims=[32,64,128], p_dims=[32,64,128,256], out_dim=256, nhead=8, nlayers=1)
out = m([c1,c2,c3], [p1,p2,p3,p4])
print("fused shape:", out.shape)
