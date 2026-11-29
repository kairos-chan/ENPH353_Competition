# these functions are used to detect different colours at different stages of the line following
import cv2
import numpy as np
 
 
def detect_red_line_y(frame, min_area=150):
    # frame: RGB image from the front camera.
    # returns the y of the lowest point of the red line, or None if no red line is visible.
 
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
 
    # red wraps around the hue axis, so use two ranges
    mask1 = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255))
    mask2 = cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
    mask = cv2.bitwise_or(mask1, mask2)
 
    # noise removal: remove small red blobs that are not the line
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
 
    # take the largest area of red and ignore small red noise
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return None
 
    line = max(contours, key=cv2.contourArea)
    ys = line[:, 0, 1]          # y of every point on the blob's outline
    return int(ys.max())        # lowest point = highest y
 
 
def detect_red_in_right_third(frame, min_pixels=500):
    # frame: RGB image from the front camera.
    # returns True if there is red in the right third of the image, else False.
 
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
 
    # red wraps around the hue axis, so use two ranges
    mask1 = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255))
    mask2 = cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
    mask = cv2.bitwise_or(mask1, mask2)
 
    # noise removal: remove small red blobs
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
 
    height, width = mask.shape[:2]
    bottom_right = mask[height // 2:, (2 * width) // 3:]
    return int(np.count_nonzero(bottom_right)) >= min_pixels

def detect_pink_in_frame(frame, min_pixels=6000):
    # frame: RGB image from the line camera.
    # returns True if there are at least min_pixels of bright pink anywhere in the image, else False.
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    # pink has approximately these settings
    mask = cv2.inRange(hsv, (140, 100, 120), (169, 255, 255))
    # noise removal: remove small pink blobs
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return int(np.count_nonzero(mask)) >= min_pixels

def _pink_mask(frame):
    # frame: RGB image. Returns a mask of bright pink/magenta pixels.
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    # pink has approximately these settings
    mask = cv2.inRange(hsv, (140, 100, 120), (169, 255, 255))
    # noise removal: remove small pink blobs
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

def pink_stats(frame, min_pixels=200):
    # Returns (pink_pixel_count, x_centre_of_pink).
    # x_centre is None if there are fewer than min_pixels of pink, so there is nothing to line up with yet.
    mask = _pink_mask(frame)
    count = int(np.count_nonzero(mask))
    if count < min_pixels:
        return count, None
    xs = np.nonzero(mask)[1]
    return count, float(xs.mean())

def tunnel_red_mask(frame):
    # frame: RGB image from the line camera. Returns a mask of the terracotta/red-brown brick walls (mono8).
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    # brick is red-brown, so allow some orange (hue up to ~18) and lower saturation / brightness than pure red
    mask1 = cv2.inRange(hsv, (0, 80, 50), (18, 255, 255))
    mask2 = cv2.inRange(hsv, (170, 80, 50), (180, 255, 255))
    mask = cv2.bitwise_or(mask1, mask2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # bridge the grey stripes on the walls

def pink_angle(roi, min_pixels):
    # return (angle_rad, centroid_x) of the largest pink blob, or None.
    # angle 0 = horizontal, > 0 = right end lower in the image.
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (140, 130, 130), (165, 255, 255))   # tight magenta only
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None, None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < min_pixels:
        return None, None

    blob = (labels == i).astype(np.uint8)
    m = cv2.moments(blob, binaryImage=True)
    theta = 0.5 * np.arctan2(2 * m['mu11'], m['mu20'] - m['mu02'])
    return theta, m['m10'] / m['m00']