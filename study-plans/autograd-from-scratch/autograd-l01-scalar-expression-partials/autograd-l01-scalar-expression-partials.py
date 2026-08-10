import numpy as np

def local_func(a, b, c):
    return a*b + c
def scalar_expression_partials(a, b, c, h):
    """
    Returns: the expression value and its three numerical partial derivatives
    """
    output = local_func(a,b,c)
    dfda = (local_func(a+h,b,c) - output) / h
    dfdb = (local_func(a,b+h,c) - output) / h
    dfdc = (local_func(a,b,c+h) - output) / h
    return (output, dfda, dfdb, dfdc)
