import numpy as np

def gradient_descent_step(values, gradients, learning_rate):
    """
    Returns: updated values and the predicted first-order objective change
    """
    new_values = list(
        np.array(values) - learning_rate*np.array(gradients)
    )
    # Assume learning_rate >= 0
    estimated_loss_change = -learning_rate*np.dot(np.array(gradients), np.array(gradients))
    return (new_values, estimated_loss_change)
