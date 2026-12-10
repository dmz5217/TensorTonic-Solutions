import numpy as np

def batch_norm_forward(x: list, gamma: list, beta: list, eps: float = 1e-5) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    x, gamma, beta = np.array(x), np.array(gamma), np.array(beta)
    ax = []
    for i in range(x.ndim):
        if i != 1:
            ax.append(i)
    ax = tuple(ax)
    mu = np.mean(x, axis=ax, keepdims=True)
    variance = np.mean((x - mu)**2, axis=ax, keepdims=True)
    x_hat_top = x - mu
    x_hat_bot = np.sqrt(variance + eps)
    x_hat = x_hat_top / x_hat_bot
    gamma = gamma.reshape(mu.shape)
    beta = beta.reshape(mu.shape)
    y = gamma * x_hat + beta
    return y    