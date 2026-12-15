import numpy as np
def max_pool_2d(image: list, kernel_size: int, stride: int) -> list:
    """
    Returns the max-pooled 2D list of floats. Rounding to four decimals is optional.
    """
    # kernel size represents int x int kernel
    image = np.array(image)
    k = kernel_size
    s = stride
    H , W = image.shape
    h = (H-k)//s + 1
    w = (W-k)//s + 1
    result = np.zeros((h,w))
    for i in range(h):
        for j in range(w):
            window = image[i*s:i*s+k, j*s:j*s+k]
            result[i,j] = np.max(window)
    return result