import torch

def softmax(x):
    if not x.is_cuda or x.requires_grad:
        raise ValueError("expected CUDA input without gradients")
    from . import _C
    return torch.ops.cuda_softmax.forward(x)

def unfused_softmax(x):
    if x.numel()==0:
        return torch.empty_like(x)
    z=x.float()
    e=(z-z.amax(dim=-1,keepdim=True)).exp()
    return (e/e.sum(dim=-1,keepdim=True)).to(x.dtype)
