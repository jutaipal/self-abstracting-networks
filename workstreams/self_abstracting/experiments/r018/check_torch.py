"""Optional PyTorch reverse-mode check, independent of the CPU study."""
import torch
from second import predict_nested

torch.manual_seed(17994)
args = [torch.randn(*shape,dtype=torch.float64,requires_grad=True)
        for shape in ((48,2),(48,8),(48,6),(7,2),(7,8))]


def f(*values):
    return predict_nested(*values,xp=torch)


if not torch.autograd.gradcheck(f,tuple(args),fast_mode=True):
    raise RuntimeError('gradcheck failed')
print('PyTorch gradcheck passed')
