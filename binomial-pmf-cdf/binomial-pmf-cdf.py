import math

def choose(a: int, b: int) -> float:
    return math.factorial(a) / (math.factorial(b)*math.factorial(a-b))

def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    pmf = choose(n,k)*(p**k)*((1-p)**(n-k))
    cdf = sum(choose(n,i)*(p**i)*((1-p)**(n-i)) for i in range(0,k+1))
    return {"pmf": pmf, "cdf": cdf}