import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    # Write code here
    x = np.array(x)
    if rng is not None:
        r = rng.random(x.shape)
    else:
        r = np.random.random(x.shape)
    keep = r >= p
    pattern = keep / (1-p)
    result = pattern * x
    return result , pattern