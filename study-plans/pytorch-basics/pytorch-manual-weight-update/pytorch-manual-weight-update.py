import torch
import torch.nn as nn

def manual_train_step(model: nn.Module, X: torch.Tensor, y: torch.Tensor, criterion: nn.Module, lr: float) -> float:
    """
    Returns the pre-update batch loss as a Python float.
    """
    batch_loss = criterion(model(X), y)
    batch_loss.backward()
    with torch.no_grad():
        for param_value in model.parameters():
            param_value -= lr * param_value.grad
    model.zero_grad()
    return batch_loss.item()
