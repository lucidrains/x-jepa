import torch
from torch.autograd import Function
import torch.distributed as dist

# helpers

def is_distributed():
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

def contiguous_clone(t):
    return t.clone(memory_format = torch.contiguous_format)

# collectives

class AllReduce(Function):
    @staticmethod
    def forward(ctx, t):
        t = contiguous_clone(t)
        dist.all_reduce(t)
        return t

    @staticmethod
    def backward(ctx, grad):
        return AllReduce.apply(grad)

def broadcast(t, src = 0):
    if not is_distributed():
        return t

    t = contiguous_clone(t)
    dist.broadcast(t, src = src)
    return t

def all_reduce(t):
    if not is_distributed():
        return t

    if torch.is_grad_enabled() and t.requires_grad:
        return AllReduce.apply(t)

    t = contiguous_clone(t)
    dist.all_reduce(t)
    return t
