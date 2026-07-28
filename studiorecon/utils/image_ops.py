"""Image and bbox helpers used by preprocessing phases."""

from __future__ import annotations

from math import floor

import cv2


def crop_square(img, bbox, rescale: float = 1.2, resize: int = 512, return_bbox: bool = False):
    min_x, min_y, width, height = bbox
    max_x = min_x + width
    max_y = min_y + height

    side = int(max(width, height) * rescale)
    center_x = (min_x + max_x) // 2
    center_y = (min_y + max_y) // 2
    x = floor(center_x - side // 2)
    y = floor(center_y - side // 2)

    pad_left = max(-x, 0)
    pad_top = max(-y, 0)
    pad_right = max(x + side - img.shape[1] + 1, 0)
    pad_bottom = max(y + side - img.shape[0] + 1, 0)

    if pad_left + pad_top + pad_right + pad_bottom > 0:
        padded = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        x += pad_left
        y += pad_top
    else:
        padded = img

    cropped = padded[y : y + side, x : x + side]
    if resize > 0:
        cropped = cv2.resize(cropped, (resize, resize))

    if not return_bbox:
        return cropped

    original_x = -pad_left if pad_left > 0 else x
    original_y = -pad_top if pad_top > 0 else y
    return cropped, [original_x, original_y, side, side]


def bbox_overlap_exceeds(bbox_i, bbox_j, threshold: float = 0.8) -> bool:
    x1, y1, w1, h1 = bbox_i
    x2, y2, w2, h2 = bbox_j
    x_left = max(x1, x2)
    x_right = min(x1 + w1, x2 + w2)
    y_top = max(y1, y2)
    y_bottom = min(y1 + h1, y2 + h2)
    if x_right <= x_left or y_bottom <= y_top:
        return False

    intersection = (x_right - x_left) * (y_bottom - y_top)
    return intersection / min(w1 * h1, w2 * h2) > threshold
