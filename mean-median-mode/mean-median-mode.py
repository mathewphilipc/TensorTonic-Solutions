from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    freq_dict = Counter(x)
    max_freq = max(freq_dict.values())
    x_mode = min(entry for entry, freq in freq_dict.items() if freq == max_freq)

    x_array = np.array(x)
    x_mean = np.mean(x_array)
    x_median = np.median(x_array)

    return {
        "mean": float(x_mean),
        "median": float(x_median),
        "mode": float(x_mode)
    }
