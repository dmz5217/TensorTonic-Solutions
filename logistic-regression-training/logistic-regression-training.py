import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code her
    row, col = X.shape
    w = np.zeros(col) # the weights are always number of features
    b = 0.0
    for _ in range(steps):
        z = X @ w + b
        p = _sigmoid(z)
        # grad_loss = X.T @ (p - y) / row
        gradloss_w = X.T @ (p - y) / row
        gradloss_b = np.mean(p - y)
        w -= lr * gradloss_w
        b -= lr * gradloss_b
        
    return (w, b)