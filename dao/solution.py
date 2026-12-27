from pathlib import Path
import ctypes as ct
import torch
import torch.nn.functional as F
from gdnbench.reference import conv1d_decode, gdn_decode, gdn_prefill, gated_rmsnorm

def state(x):
    return F.pad(x[:, -4:], (0, 0, max(0, 4-x.size(1)), 0)).transpose(1,2).contiguous()

from gdnbench.cuda import load_cuda, ptr, stream
lib = load_cuda([str(Path(__file__).with_name('forward.cu'))], name='dao',extra_flags=['--expt-relaxed-constexpr'])
launch = lib.forward
launch.argtypes = [ct.c_void_p]*3 + [ct.c_int]*2 + [ct.c_void_p]
launch.restype = ct.c_int

def conv1d_prefill(x,w):
    y = torch.empty_like(x)
    rc = launch(ptr(x),ptr(w),ptr(y),x.shape[0],x.shape[1],stream())
    if rc:
        raise RuntimeError(rc)
    return y, state(x)
