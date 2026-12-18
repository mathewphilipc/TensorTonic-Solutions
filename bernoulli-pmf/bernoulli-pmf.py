import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    return {"pmf": [(p if entry == 1 else 1 - p) for entry in x], "mean": p, "variance": p*(1-p)}