import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    # Write code here
    x = np.array(x)
    m = np.max(x, axis = -1, keepdims=True) # case 2: shape (2,1)
    print("m:", m)
    p_top = np.exp(x - m) # case 2: shape (2,3)
    print("p_top:", p_top)
    p_bot = np.sum(np.exp(x - m), axis = -1, keepdims=True) # case 2: shape (2, 1)
    print("p_bot:", p_bot)
    p = p_top / p_bot
    return p
    