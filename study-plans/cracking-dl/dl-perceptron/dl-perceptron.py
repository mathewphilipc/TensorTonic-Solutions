import numpy as np

def perceptron(X: list, y: list, lr: float = 0.1, epochs: int = 100) -> tuple:
    """
    Returns the trained weight list and bias.
    """
    X_arr = np.array(X, dtype=np.float64)
    y_arr = np.array(y, dtype=np.int64)
    num_inputs = X_arr.shape[0]
    input_size = X_arr.shape[1]

    # Initialize weights
    bias = 0.0
    weights = np.zeros(shape=input_size)

    # Single batch
    for epoch in range(epochs):
        for i in range(num_inputs):
            curr_x = X_arr[i]
            curr_y = y_arr[i]
            z = np.dot(curr_x, weights) + bias
            y_hat = 1 if z >= 0.0 else 0
            delta = curr_y - y_hat
            bias = bias + lr*delta
            weights = weights + lr*delta*curr_x

    return [weights, bias]
        
    
