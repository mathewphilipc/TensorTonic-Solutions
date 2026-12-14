import torch

def softmax(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 probability tensor with the same shape as logits.
    """
    exp_logits = torch.exp(logits - torch.max(logits, dim=1, keepdim=True)[0])
    row_norms = torch.sum(exp_logits, dim=1, keepdim=True)
    return exp_logits / row_norms
