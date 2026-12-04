# motion detection by frame differencing. only valid while the robot is standing still,
# any pixels that change inside the region of interest are for the car

# this is the one linefollower.py uses, the car_detection.py is a copy used for testing
from collections import deque

import cv2
import numpy as np


class CarPassTracker:
    # Call update(frame) on every front-camera frame while waiting at the loop.
    # passed becomes True once the car has been seen moving in the ROI and has then been
    # gone for `missing_frames` consecutive frames.

    def __init__(self, roi=(1 / 3, 0.0, 2 / 3, 1.0), diff_gap=3, thresh=25,
                 min_area=6000, missing_frames=8):
        self.roi = roi                        # (x0, y0, x1, y1) as fractions of the image
        self.diff_gap = diff_gap              # compare with the frame this many steps back
        self.thresh = thresh                  # brightness change that counts as motion
        self.min_area = min_area              # smallest moving blob (px) that counts as the car
        self.missing_frames = missing_frames  # empty frames in a row before "car has passed"
        self.reset()

    def reset(self):
        """Call when entering WAIT (after the robot has settled) so old frames are dropped."""
        self.history = deque(maxlen=self.diff_gap + 1)
        self.seen = False
        self.missing = 0

    def update(self, frame):
        """frame: RGB image. Returns (passed, motion_mask, box) where box is
        (x_min, y_min, x_max, y_max) of the moving blob or None."""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = (int(self.roi[0] * w), int(self.roi[1] * h),
                          int(self.roi[2] * w), int(self.roi[3] * h))

        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (7, 7), 0)
        self.history.append(gray)

        motion = np.zeros_like(gray)
        if len(self.history) < self.history.maxlen:
            return False, motion, None          

        diff = cv2.absdiff(gray, self.history[0])
        _, binary = cv2.threshold(diff, self.thresh, 255, cv2.THRESH_BINARY)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        binary = cv2.dilate(binary, np.ones((5, 5), np.uint8), iterations=2)
        motion[y0:y1, x0:x1] = binary[y0:y1, x0:x1]   # ignore everything outside the ROI

        contours, _ = cv2.findContours(motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) >= self.min_area]

        if contours:
            self.seen = True
            self.missing = 0
            x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
            return False, motion, (x, y, x + bw, y + bh)

        if self.seen:
            self.missing += 1
            if self.missing >= self.missing_frames:
                self.reset()
                return True, motion, None
        return False, motion, None

    def draw_debug(self, frame, motion, box, label=''):
        """RGB debug image: ROI outline in yellow, moving pixels tinted, green box on the car."""
        h, w = frame.shape[:2]
        debug = frame.copy()
        debug[motion > 0] = (0.5 * debug[motion > 0] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        cv2.rectangle(debug, (int(self.roi[0] * w), int(self.roi[1] * h)),
                      (int(self.roi[2] * w), int(self.roi[3] * h)), (255, 255, 0), 1)
        if box is not None:
            cv2.rectangle(debug, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        if label:
            cv2.putText(debug, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return debug