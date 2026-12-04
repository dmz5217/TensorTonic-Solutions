import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    # Write code here
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    Li = np.zeros(len(y_true))
    for i in range(len(y_true)):
        y_t = y_true[i]
        y_p = y_pred[i]
        picked = y_p[y_t]
        Li[i] = -np.log(picked)
    print("Li", Li)
    L = 1/len(y_true) * np.sum(Li)
    print("L", L)
    return L