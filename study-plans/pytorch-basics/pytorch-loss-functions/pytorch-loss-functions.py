import torch

def single_huber(abs_error: float, delta: float = 1.0):
    if abs_error <= delta:
        return abs_error**2 / 2
    else:
        return delta*(abs_error - delta/2)

def compute_loss(pred: torch.Tensor, target: torch.Tensor, method: str, delta: float = 1.0) -> float:
    """
    Returns the mean loss as a Python float.
    """
    if method == "mse":
        return (torch.sum((pred - target)**2) / pred.shape[0]).item()
    elif method == "huber":
        return sum(single_huber(torch.abs(err), delta).item() for err in pred - target) / pred.shape[0]
    elif method == "cross_entropy":
        shifted = pred - pred.max(dim=1, keepdim=True).values
        log_partition = shifted.exp().sum(dim=1).log()
        target_logits = shifted[torch.arange(pred.shape[0]), target]
        return (log_partition - target_logits).mean().item()
    else:
        return -1.0
