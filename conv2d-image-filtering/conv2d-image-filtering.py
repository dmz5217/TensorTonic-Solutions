import numpy as np
def conv2d(image: list, kernel: list, stride: int = 1, padding: int = 0) -> list:
    """
    Returns a two-dimensional list.
    """
    # Write code here
    p = padding
    s = stride
    image = np.array(image)
    kernel = np.array(kernel)
    H, W = image.shape
    Xpad = np.zeros((H+2*p, W+2*p))
    Xpad[p:p+H,p:p+W] = image
    Kh, Kw = kernel.shape
    H_out = (H + 2*p - Kh) // s + 1
    W_out = (W + 2*p - Kw) // s + 1
    result = np.zeros((H_out, W_out))
    for i in range(H_out):
        for j in range(W_out):
            window = Xpad[i*s:i*s+Kh, j*s:j*s+Kw]
            result[i,j] = np.sum(window * kernel)
    return result