import numpy as np

def local_func(a, b, c, f):
    return (a*b + c)*f
    
def gradient_check_product_chain(a, b, c, f, h):
    """
    Returns: the loss, analytic gradients, numerical gradients, and maximum absolute disagreement
    """
    output = local_func(a, b, c, f)
    analytic_derivatives = [b*f, a*f, f, a*b + c]
    numerical_derivatives = [
        (local_func(a+h, b, c, f) - output)/h,
        (local_func(a, b+h, c, f) - output)/h,
        (local_func(a, b, c+h, f) - output)/h,
        (local_func(a, b, c, f+h) - output)/h
    ]
    max_error = np.max(np.absolute(np.array(analytic_derivatives) - np.array(numerical_derivatives)))
    return (output, analytic_derivatives, numerical_derivatives, max_error)