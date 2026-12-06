import torch

def create_tensor(method: str, shape: list, value: float = 0.0) -> torch.Tensor:
    """
    Returns a float32 tensor with the requested shape.
    """
    if (method == "zeros"):
        return torch.zeros(shape)
    elif (method == "ones"):
        return torch.ones(shape)
    else:
        return torch.full(size=shape, fill_value=value, dtype=torch.float32)
    
