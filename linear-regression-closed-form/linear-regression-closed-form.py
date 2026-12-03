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
    row, col = X.shape
    print(col)
    w = np.zeros(col)
    lr = 0.01
    for _ in range(10000):
        # predict
        prediction = X @ w
        # grad loss
        gradloss_w = 1 / row * (X.T @ (prediction - y))
        # update
        w -= lr * gradloss_w

    return w