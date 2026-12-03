import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    # Write code here
    x = np.array(x)
    m = np.max(x, axis=-1, keepdims=True)
    top = np.exp(x-m)
    bottom = np.sum(np.exp(x-m),axis=-1, keepdims=True)
    p = top / bottom
    return p