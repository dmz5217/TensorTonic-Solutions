import numpy as np
def k_means_assignment(points: list, centroids: list) -> list:
    """
    Returns the nearest-centroid index for every point.
    """
    # Write code here
    points = np.array(points)
    row, col = points.shape
    assignment = np.zeros(row, dtype=int)
    for i in range(row):
        # point = [1, 1]
        point = points[i]
        inside = np.sum((centroids - point)**2, axis=1)
        print("inside:", inside)
        assignment[i] = np.argmin(inside)
        print("assignment:", assignment)
    return assignment