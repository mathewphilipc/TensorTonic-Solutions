import torch

def activate(x: torch.Tensor, method: str = "relu") -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as x.
    """
    if method == "sigmoid":
        return torch.nn.Sigmoid()(x)
    elif method == "tanh":
        return torch.nn.Tanh()(x)
    elif method == "leaky_relu":
        return torch.nn.LeakyReLU(negative_slope=0.01)(x)
    else:
        return torch.nn.ReLU()(x)
