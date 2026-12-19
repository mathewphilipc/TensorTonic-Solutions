import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    # If axis == 0, this mean comes from summing along the 0th dimension.
    # Equivalently, mean_i ~ sum_j X_{ij} / dim_0.
    # Equivalently, each column collapses to its mean, leaving a single row.
    # Equivalently, we collapse dim_0 \times dim_1] -> 1 x D_1
    # keepdims ensures result is 1 x D_1 rather than just D_1
    # Naive subtracting X - X_mean WAI thanks to numpy broadcasting
    # Similar comments apply to X_std, and likewise for axis=1
    X_mean = np.mean(X, axis=axis, keepdims=True)
    X_std = np.std(X, axis=axis, keepdims=True)
    # Rescale by 1/std, or 0 if |std| <= eps
    conditions = [np.abs(X_std) > eps, np.abs(X_std) <= eps]
    functions = [lambda x: 1/x, lambda x: 0.0]
    rescalings = np.piecewise(X_std, conditions, functions)
    X_output = (X - X_mean)*rescalings
    return X_output
