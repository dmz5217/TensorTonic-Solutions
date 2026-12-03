import numpy as np
from numpy.linalg import inv

def linear_regression_closed_form(X: list, y: list) -> list:
    """
    Returns the optimal weight vector as a list.
    """
    # Write code here
    # linear regression has closed form and gradient descent
    # Xb = np.hstack([np.ones((X.shape[0],1)),X])
    X = np.array(X)
    y = np.array(y)
    w = np.linalg.solve(X.T @ X, X.T @ y)

    return w