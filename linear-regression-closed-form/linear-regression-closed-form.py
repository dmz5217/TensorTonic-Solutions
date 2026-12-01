import numpy as np
from numpy.linalg import inv

def linear_regression_closed_form(X: list, y: list) -> list:
    """
    Returns the optimal weight vector as a list.
    """
    # Write code here
    # linear regression has closed form and gradient descent
    X = np.array(X)
    w = inv(X.T @ X) @ X.T @ y
    return w