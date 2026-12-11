import numpy as np
def IoU(box1, box2):
    # box = [left, top, right, bot] = [0, 1, 2, 3] idx
    left_I = max(box1[0],box2[0])
    top_I = max(box1[1],box2[1])
    right_I = min(box1[2],box2[2])
    bot_I = min(box1[3],box2[3])
    area_box1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area_box2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    area_I = max(0, right_I - left_I) * max(0, bot_I - top_I)
    union = (area_box1 + area_box2 - area_I)
    if union == 0:
        return 0.0
    
    return area_I / union 

def nms(boxes: list, scores: list, iou_threshold: float) -> list:
    """
    Returns the retained original box indices in selection order.
    """
    boxes = np.array(boxes)
    scores = np.array(scores)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order) > 0:
        best = order[0]
        keep.append(int(best))
        remaining = []
        for i in order[1:]:
            if IoU(boxes[best],boxes[i]) <= iou_threshold:
                remaining.append(i)
        order = remaining
    
    return keep