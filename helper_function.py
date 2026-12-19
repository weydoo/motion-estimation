import math
import cv2


def arrowdraw(img, x1, y1, x2, y2):
    # This computes the magnitude and colour codes the arrows by the intensity of the movement. 

    mag = math.hypot(x2 - x1, y2 - y1)
    if mag < 6:
        color = (0, 255, 0)     # green
    elif mag < 12:
        color = (0, 255, 255)   # yellow
    else:
        color = (0, 0, 255)     # red

    # This scales the displacement to make the arrows more visible
    scale = 1.2
    x2 = int(x1 + (x2 - x1) * scale)
    y2 = int(y1 + (y2 - y1) * scale)

    # Draw arrow
    overlay = img.copy()
    cv2.arrowedLine(overlay, (x1, y1), (x2, y2), color, 2, tipLength=0.3)
    return cv2.addWeighted(overlay, 0.7, img, 0.3, 0)

