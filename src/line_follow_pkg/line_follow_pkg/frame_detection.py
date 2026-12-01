import cv2 as cv
import numpy as np
import os

BLUE_LO = (105, 50, 30)
BLUE_HI = (135, 255, 255)

def blue_border_visible(frame, min_area_frac=0.02, edge_margin=4):
    """True if a big enough blue region is fully inside the frame."""
    h, w = frame.shape[:2]
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, BLUE_LO, BLUE_HI)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    
    cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False

    cnt = max(cnts, key=cv.contourArea)
    if cv.contourArea(cnt) < min_area_frac * w * h:
        return False
    
    x, y, bw, bh = cv.boundingRect(cnt)
    if (x < edge_margin or y < edge_margin or
            x + bw > w - edge_margin or y + bh > h - edge_margin):
        return False
    return True


class PhotoTaker:
    """Takes n photos while a blue border is in view, one every `every` valid frames."""
    def __init__(self, n=5, every=2, lost_limit=5, save_dir=os.path.expanduser("~/clue_photos")):
        self.n = n
        self.every = every
        self.lost_limit = lost_limit
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.board_id = 0
        self.reset()

    def reset(self):
        self.photos = []
        self.valid_seen = 0
        self.lost = 0
        self.active = False

    def update(self, frame):
        """Call on every camera frame. Returns the list of photos once the
        board has passed, otherwise None."""
        if blue_border_visible(frame):
            self.active = True
            self.lost = 0
            self.valid_seen += 1
            if self.valid_seen % self.every == 0 and len(self.photos) < self.n:
                self.photos.append(frame.copy())
            return None

        # border not visible
        if self.active:
            self.lost += 1
            if self.lost >= self.lost_limit:
                done = self.photos
                for i, p in enumerate(done):
                    cv.imwrite(f"{self.save_dir}/board{self.board_id}_{i}.png", p)
                self.board_id += 1
                self.reset()
                return done or None
        return None