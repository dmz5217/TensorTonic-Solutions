import numpy as np
def k_means_assignment(points: list, centroids: list) -> list:
    """
    Returns the nearest-centroid index for every point.
    """
    # Write code here
    points = np.array(points)
    centroids = np.array(centroids)
    result = np.zeros(len(points))
    for i in range(len(points)):
        p = points[i]
        inside = np.sum((p - centroids)**2, axis=1)
        assignment = np.argmin(inside)
        print(assignment)
        result[i] = assignment
    return result