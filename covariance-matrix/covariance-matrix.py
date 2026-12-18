import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    # Input shape has X[i][j] giving feature j for sample i
    num_samples = len(X)
    num_features = len(X[0])
    # Compute mean for each feature
    feature_means = [(sum(X[i][j] for i in range(num_samples)))/num_samples for j in range(num_features)]
    print(f"feature_means = {feature_means}")
    output = np.zeros([num_features, num_features])
    for i in range(num_features):
        for j in range(num_features):
            # compute Bessel-corrected expect product of deviations
            output[i][j] = sum((X[k][i] - feature_means[i])*(X[k][j] - feature_means[j]) for k in range(num_samples))/(num_samples-1)
    return output