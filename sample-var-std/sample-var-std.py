import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    length = len(x)
    mean = sum(item for item in x) / (length )
    variance = sum((item - mean)*(item - mean) for item in x) / (length - 1)
    stddev = np.sqrt(variance)
    return {"variance": float(variance), "standard_deviation": float(stddev)}
    # Write code here
    pass