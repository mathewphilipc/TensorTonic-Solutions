import torch
import torch.nn as nn

class Dropout(nn.Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.dropout_prob = p
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor with the same shape as x.
        """
        if self.training:
            print("Training means dropout")
            p = self.dropout_prob
            if p == 1:
                # Guaranteed uniform drop, return all zeros
                return x*0
            return x*(x.bernoulli(1 - p)) / (1 - p)
        else:
            return x
