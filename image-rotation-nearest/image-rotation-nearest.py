import math
import numpy as np

def rotate_image(image: list, angle_degrees: float) -> list:
    """
    Returns the counterclockwise nearest-neighbor rotation.
    """
    # Write code here
    image = np.array(image)
    H, W = image.shape
    result = np.zeros((H,W))
    for i in range(H):
        for j in range(W):
            cy = (H-1) / 2
            cx = (W-1)/2
            theta = angle_degrees * math.pi/180
            dy = i - cy
            dx = j - cx
            sy = round(cy + dy*math.cos(theta) + dx*math.sin(theta))
            sx = round(cx - dy*math.sin(theta) + dx*math.cos(theta))
            if 0 <= sy < H and 0 <= sx < W:
                result[i,j] = image[sy,sx]
    return result.tolist()