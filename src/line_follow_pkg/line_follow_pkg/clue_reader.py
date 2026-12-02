# clueboard reader: raw camera photo to cropped letter images for the neural network.

import cv2 as cv
import numpy as np

HUE = 120                         # OpenCV HSV hue centre of the clueboard blue (0-179)
board_width = 700
board_height = 400                

LETTER_H, LETTER_W = 56, 40       # matches the NN input
USE_INK_COUNT = True              # False = old behaviour for choosing the number of letters in a word (was trying different things)
SIDE_BEARING = 0.12               # blank space on each side of a glyph, as a fraction of the character pitch
V_PAD = 0.12                      # extra room above/below the letters, as a fraction of the text height
                                  # height change


# ---------------------------------------------------------------- helpers
def find_contours_by_hue(img, hue, external, dark_th=40, light_th=255,
                         low_sat_th=30, high_sat_th=255, tol=15):
    h_min = max(0, hue - tol)
    h_max = min(179, hue + tol)
    retrieval = cv.RETR_EXTERNAL if external else cv.RETR_LIST
    img_hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    hue_mask = cv.inRange(img_hsv, (h_min, low_sat_th, dark_th), (h_max, high_sat_th, light_th))
    contours, _ = cv.findContours(hue_mask, retrieval, cv.CHAIN_APPROX_TC89_L1)
    return contours


def find_contour_corners(img, contour):
    img_h, img_w = img.shape[:2]
    diag = img_h + img_w
    min_dist = [diag] * 4
    corners = np.float32([[0, 0]] * 4)
    for coordinate in contour:
        x = float(coordinate[0][0])
        y = float(coordinate[0][1])
        dists = [x + y, img_w - x + y, x + img_h - y, diag - x - y]
        for i in range(4):
            if dists[i] < min_dist[i]:
                min_dist[i] = dists[i]
                corners[i] = [x, y]
    return corners


def organize_points(points):
    # Returns 4 points ordered (NW, NE, SW, SE).
    pts = np.asarray(points, dtype=np.float32)
    y_order = np.argsort(pts[:, 1])
    top_two = pts[y_order[:2]]
    bot_two = pts[y_order[2:]]
    nw, ne = top_two[np.argsort(top_two[:, 0])]
    sw, se = bot_two[np.argsort(bot_two[:, 0])]
    return np.array([nw, ne, sw, se], dtype=np.float32)


def _find_whiteboard_region(img, dst_corners):
    #Finds the bright, low-saturation whiteboard inside the warped clueboard.
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    wb_mask = cv.inRange(hsv, (0, 0, 120), (179, 90, 255))
    wb_mask = cv.morphologyEx(wb_mask, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv.findContours(wb_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    h, w = img.shape[:2]
    valid = [c for c in contours if cv.contourArea(c) >= 0.08 * h * w]
    if not valid:
        return None

    best = max(valid, key=cv.contourArea)
    box = cv.boxPoints(cv.minAreaRect(best)).astype(np.float32)
    ordered = organize_points(box)
    dst_h, dst_w = int(dst_corners[3][1]), int(dst_corners[3][0])
    M = cv.getPerspectiveTransform(ordered, dst_corners)
    return cv.warpPerspective(img, M, (dst_w, dst_h))


def zoom_to_largest_contour_by_hue(img, hue, dst_corners):
    dst_h, dst_w = int(dst_corners[3][1]), int(dst_corners[3][0])

    if hue == -1:
        wb = _find_whiteboard_region(img, dst_corners)
        if wb is not None:
            return wb
        contours = find_contours_by_hue(img, 0, external=True, dark_th=100,
                                        low_sat_th=0, high_sat_th=80, tol=179)
    else:
        contours = find_contours_by_hue(img, hue, external=True)

    if not contours:
        return cv.resize(img, (dst_w, dst_h))
    largest = max(contours, key=cv.contourArea)
    if cv.contourArea(largest) <= 0:
        return cv.resize(img, (dst_w, dst_h))

    corners = find_contour_corners(img, largest)
    M = cv.getPerspectiveTransform(corners, dst_corners)
    return cv.warpPerspective(img, M, (dst_w, dst_h))


# ------------------------------------------------- clean text-only mask
def get_text_mask(img, hue, tol=15, sat_min=90, val_min=40, margin=6, min_area=12):
    """Mask containing only the blue letters: no graphic, no board border.

    - high saturation threshold drops the black/gray graphic lines (and red gear is a different hue)
    - edge margin removes the thin blue border that hugs the whiteboard crop
    - connected-component filters keep only blobs that look like letters
      (similar height, same row), so every threshold scales with the photo
    """
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv,
                      (max(0, hue - tol), sat_min, val_min),
                      (min(179, hue + tol), 255, 255))

    mask[:margin, :] = 0
    mask[-margin:, :] = 0
    mask[:, :margin] = 0
    mask[:, -margin:] = 0

    n, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    comps = [i for i in range(1, n) if stats[i, cv.CC_STAT_AREA] >= min_area]
    if not comps:
        return np.zeros_like(mask)

    max_h = max(stats[i, cv.CC_STAT_HEIGHT] for i in comps)
    comps = [i for i in comps if stats[i, cv.CC_STAT_HEIGHT] >= 0.5 * max_h]

    centres = {i: stats[i, cv.CC_STAT_TOP] + stats[i, cv.CC_STAT_HEIGHT] / 2 for i in comps}
    med = np.median(list(centres.values()))
    comps = [i for i in comps if abs(centres[i] - med) <= 0.5 * max_h]

    return np.isin(labels, comps).astype(np.uint8) * 255


def estimate_cell_count(zoomed_text):
    # counts character cells from the ink itself.
    
    cols = (zoomed_text > 0).sum(axis=0) >= 2
    runs, start = [], None
    for x, on in enumerate(cols):
        if on and start is None:
            start = x
        elif not on and start is not None:
            runs.append((start, x - 1))
            start = None
    if start is not None:
        runs.append((start, len(cols) - 1))
    if len(runs) == 2:
        return 2          # two separate glyphs = two characters
    if len(runs) < 3:
        return None
    centres = np.array([(a + b) / 2.0 for a, b in runs])
    diffs = np.diff(centres)
    diffs = diffs[diffs >= 0.5 * np.median(diffs)]
    pitch = float(np.min(diffs))
    if pitch <= 1.0:
        return None
    return int(round((centres[-1] - centres[0]) / pitch)) + 1


# ------------------------------------------------------ letter chopping
def chop_to_letters(img, hue, return_debug=False):
    # Returns a list of LETTER_H x LETTER_W uint8 images (None for a blank cell / space).
    letter_corners = np.float32([[0, 0], [LETTER_W, 0], [0, LETTER_H], [LETTER_W, LETTER_H]])

    zoomed_height, zoomed_width = 100, 350
    zoomed_corners = np.float32([[0, 0], [zoomed_width, 0],
                                 [0, zoomed_height], [zoomed_width, zoomed_height]])

    letter_hw_ratio = 1 / 1.3

    text_mask = get_text_mask(img, hue)
    pts = cv.findNonZero(text_mask)
    if pts is None:
        return ([], text_mask) if return_debug else []

    rect_points = cv.boxPoints(cv.minAreaRect(pts)).astype(np.float32)
    ordered = organize_points(rect_points)
    M = cv.getPerspectiveTransform(ordered, zoomed_corners)
    zoomed = cv.warpPerspective(img, M, (zoomed_width, zoomed_height))
    zoomed_text = cv.warpPerspective(text_mask, M, (zoomed_width, zoomed_height))

    word_width = max(0.5 * (ordered[1][0] + ordered[3][0] - ordered[0][0] - ordered[2][0]), 1.0)
    char_height = max(0.5 * (ordered[2][1] + ordered[3][1] - ordered[0][1] - ordered[1][1]), 1.0)
    char_width = max(char_height * letter_hw_ratio, 1e-5)
    n_guess = word_width / char_width

    min_error = 1e9
    n_best = max(1, int(round(n_guess)))
    n_candidates = np.linspace(max(1, np.floor(n_guess) - 1), np.ceil(n_guess) + 1, 4).astype(np.uint8)
    while len(n_candidates) > 1 and (n_candidates[-1] / n_candidates[0] >= 2.0):
        n_candidates = n_candidates[1:]

    eroded = cv.erode(zoomed_text, np.ones((3, 3), np.uint8))
    character_mask = eroded if cv.countNonZero(eroded) > 0 else zoomed_text

    for n in n_candidates:
        if n == 0:
            continue
        cut_mask = []
        cuts = set(np.round(zoomed_width / n * np.linspace(1, n - 1, n - 1)).astype(int))
        for i in range(zoomed_width):
            if i in cuts:
                cut_mask.append(0.58)
            elif (i + 1 in cuts) or (i - 1 in cuts):
                cut_mask.append(0.16)
            elif (i + 2 in cuts) or (i - 2 in cuts):
                cut_mask.append(0.05)
            else:
                cut_mask.append(0.0)
        error = np.linalg.norm(np.matmul(character_mask, cut_mask)) ** 0.5 / n
        if error <= min_error:
            min_error = error
            n_best = int(n)

    n_runs = estimate_cell_count(zoomed_text)
    if USE_INK_COUNT and n_runs is not None and abs(n_runs - n_guess) <= 1.5:
        n_best = n_runs

    # horizontal: letters are tight on the sides
    pitch = word_width / max(n_best - 2 * SIDE_BEARING, 0.5)
    pad = SIDE_BEARING * pitch
    top_dir = ordered[1] - ordered[0]
    top_dir = top_dir / max(float(np.linalg.norm(top_dir)), 1e-6)
    bot_dir = ordered[3] - ordered[2]
    bot_dir = bot_dir / max(float(np.linalg.norm(bot_dir)), 1e-6)
    padded = ordered.copy()
    padded[0] -= top_dir * pad
    padded[1] += top_dir * pad
    padded[2] -= bot_dir * pad
    padded[3] += bot_dir * pad

    # vertical: the letter box is also tight on top/bottom 
    left_vec = padded[2] - padded[0]
    right_vec = padded[3] - padded[1]
    left_dir = left_vec / max(float(np.linalg.norm(left_vec)), 1e-6)
    right_dir = right_vec / max(float(np.linalg.norm(right_vec)), 1e-6)
    v_pad = V_PAD * 0.5 * (float(np.linalg.norm(left_vec)) + float(np.linalg.norm(right_vec)))
    padded[0] -= left_dir * v_pad
    padded[1] -= right_dir * v_pad
    padded[2] += left_dir * v_pad
    padded[3] += right_dir * v_pad

    M = cv.getPerspectiveTransform(padded.astype(np.float32), zoomed_corners)
    zoomed = cv.warpPerspective(img, M, (zoomed_width, zoomed_height), borderMode=cv.BORDER_REPLICATE)
    zoomed_text = cv.warpPerspective(text_mask, M, (zoomed_width, zoomed_height))

    gray = cv.cvtColor(zoomed, cv.COLOR_BGR2GRAY)
    _, thresheld = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

    cut_x = np.round(zoomed_width / n_best * np.linspace(0, n_best, n_best + 1))
    letters = []
    for c in range(len(cut_x) - 1):
        x0, x1 = int(cut_x[c]), int(cut_x[c + 1])

        # blank cell (the gap between two words) gives None, so it can become a space
        cell = zoomed_text[:, x0:x1]
        if cell.size == 0 or cv.countNonZero(cell) < 0.02 * cell.size:
            letters.append(None)
            continue

        x_corners = np.float32([[x0, 0], [x1, 0], [x0, zoomed_height], [x1, zoomed_height]])
        T = cv.getPerspectiveTransform(x_corners, letter_corners)
        letters.append(cv.warpPerspective(thresheld, T, (LETTER_W, LETTER_H)))

    return (letters, text_mask) if return_debug else letters


def extract_letters_from_image(img, hue=120, return_debug=False):
    new_corners = np.float32([[0, 0], [board_width, 0],
                              [0, board_height], [board_width, board_height]])
    clueboard = zoom_to_largest_contour_by_hue(img, hue, new_corners)
    whiteboard = zoom_to_largest_contour_by_hue(clueboard, -1, new_corners)

    half_h = board_height // 2
    top_cb = whiteboard[:half_h]
    bottom_cb = whiteboard[half_h:board_height]

    if return_debug:
        top, top_mask = chop_to_letters(top_cb, hue, return_debug=True)
        bot, bot_mask = chop_to_letters(bottom_cb, hue, return_debug=True)
        return top, bot, clueboard, whiteboard, top_mask, bot_mask

    return chop_to_letters(top_cb, hue), chop_to_letters(bottom_cb, hue)
