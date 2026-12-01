import numpy as np
from numpy.linalg import inv

def linear_regression_closed_form(X: list, y: list) -> list:
    """
    Returns the optimal weight vector as a list.
    """
    # Write code here
    # linear regression has closed form and gradient descent
    lr = 0.01
    X = np.array(X)
    n, d = X.shape
    w = np.zeros(d)
    for _ in range(10000):
        y_hat = X @ w
        error = y_hat - y
        grad = X.T @ error / n
        w -= lr * grad
    
    return w