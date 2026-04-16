import cv2
import numpy as np


def detect_hand_region(image_bgr):
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    lower_skin = np.array([0, 20, 40], dtype=np.uint8)
    upper_skin = np.array([25, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return image_bgr

    largest = max(contours, key=cv2.contourArea)

    if cv2.contourArea(largest) < 1000:
        return image_bgr

    x, y, w, h = cv2.boundingRect(largest)

    pad = 20
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, image_bgr.shape[1])
    y2 = min(y + h + pad, image_bgr.shape[0])

    hand_crop = image_bgr[y1:y2, x1:x2]

    if hand_crop.size == 0:
        return image_bgr

    return hand_crop