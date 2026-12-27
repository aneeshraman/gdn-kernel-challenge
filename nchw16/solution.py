from pathlib import Path
import ctypes as ct
import torch
import torch.nn.functional as F
from gdnbench.reference import conv1d_decode, gdn_decode, gdn_prefill, gated_rmsnorm

def state(x):
    return F.pad(x[:, -4:], (0, 0, max(0, 4-x.size(1)), 0)).transpose(1,2).contiguous()

def conv1d_prefill(x,w):
    a = x.transpose(1,2).unsqueeze(2).to(dtype=torch.float16,memory_format=torch.contiguous_format)
    z = torch.ops.aten.cudnn_convolution.default(a, w[:,None,None,:].to(torch.float16), [0,3], [1,1], [1,1], 6144, True, False, False)
    return F.silu(z[:,:,0,:x.size(1)].transpose(1,2).float()).to(x.dtype).contiguous(), state(x)
