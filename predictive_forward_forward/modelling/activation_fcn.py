
import torch


def temp_softmax(x, tau=0.0):  # temperature-controlled softmax activation
    if tau > 0.0:
        x = x / tau
    m = torch.max(x, 1, keepdim=False)
    max_x = torch.unsqueeze(m.values, 1)
    exp_x = torch.exp(torch.subtract(x, max_x))
    res = exp_x / torch.unsqueeze(torch.sum(exp_x, 1), 1)
    return res

# Original code
# def relu(x):
#     out = torch.nn.functional.relu(x)

#     def grad(upstream):
#         dx = torch.ones(x.shape)
#         return upstream * dx
#     return out, grad

# Our impl.
class Relu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return torch.nn.functional.relu(input)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        return grad_output * torch.ones(input.shape) 
