# Extracted from raw model response; not independently modified.
import math
def h(objects):
    target_pos = (4.5, 2)
    target_col = 4
    target_row = 2
    for obj in objects:
        if obj['colour'] == 15:
            cx, cy = obj['centroid'][0], obj['centroid'][1]
            dist = math.sqrt((cx - target_col)**2 + (cy - target_row)**2)
            return dist
    return float('inf')
