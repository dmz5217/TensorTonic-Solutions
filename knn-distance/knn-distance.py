import numpy as np

def knn_distance(X_train: list, X_test: list, k: int) -> np.ndarray:
    """
    Returns a NumPy array with shape (n_test, k).
    """
    # Write code here
    if len(X_test) == 0:
        return np.full((0, k), -1, dtype=int)
    if len(X_train) == 0:
        return np.full((len(X_test), k), -1, dtype=int)
    X_train = np.array(X_train, dtype=float).reshape(len(X_train), -1)
    X_test  = np.array(X_test,  dtype=float).reshape(len(X_test), -1)
    result = np.full((len(X_test),k), -1, dtype=int)
    for i in range(len(X_test)):
        test = X_test[i]
        inside = np.sum((test - X_train)**2, axis=1)
        d = np.sqrt(inside)
        argsort = np.argsort(d)[:k]
        print(argsort)
        result[i, :len(argsort)] = argsort

    return result