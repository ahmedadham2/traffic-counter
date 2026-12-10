"""Moving-object detection by background subtraction. CPU only, no model weights."""
import cv2
import numpy as np


class MotionDetector:
    def __init__(self, min_area=1500, history=300, var_threshold=32):
        self.min_area = min_area
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=False)
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    def detect(self, frame):
        """Return list of (x, y, w, h) boxes for moving blobs."""
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        mask = self.bg.apply(blur)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) >= self.min_area]
