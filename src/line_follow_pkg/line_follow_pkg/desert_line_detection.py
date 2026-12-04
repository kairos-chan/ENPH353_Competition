# Desert line detection, use HSV mask to line detect (params adjusted on google colab)

import cv2
import numpy as np

LINE_S_MAX = 65    # raise if the line has gaps, lower if grass shows up
LINE_V_MIN = 130   # lines are brighter than the dark road, lower if the line disappears
THICK_PX = 40      # anything wider than this many pixels is cliff, not line (must be wider than the line looks)


def line_mask(roi_rgb):
    # roi_rgb: RGB image from the line camera, already cropped/zeroed to the region of interest.
    # returns a mono8 mask, white where the line is (same convention as the road threshold).
    blurred = cv2.GaussianBlur(roi_rgb, (5, 5), 0)          # also softens the camera noise
    hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 0, LINE_V_MIN), (179, LINE_S_MAX, 255))

    # remove thick regions, opening with a big kernel keeps only blobs wider than THICK_PX,
    # which are grown a little and cut out of the mask so the cliff's edges go too
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (THICK_PX, THICK_PX))
    thick = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    thick = cv2.dilate(thick, np.ones((9, 9), np.uint8))
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(thick))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))    # remove specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))   # bridge gaps in the faint line
    return mask