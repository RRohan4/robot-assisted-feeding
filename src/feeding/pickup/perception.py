"""RGB-only coloured-block pointing. No calibration or object-pose access."""
import cv2
import numpy as np


class ColorKeypoints:
    def __init__(self, color='blue'):
        self.color = color
        self.lower, self.upper, self.top_lower, self.top_upper = {
            'blue': ([95, 140, 40], [130, 255, 255], [95, 140, 200], [130, 255, 255]),
            'purple': ([118, 18, 70], [170, 110, 255], [138, 20, 155], [165, 100, 255]),
        }[color]

    def pixels(self, observation):
        hsv = cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2HSV)
        # Group the whole object, including its shadowed pixels.
        mask = cv2.inRange(hsv, np.array(self.lower), np.array(self.upper))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        if not contours or cv2.contourArea(contours[0]) < 40:
            raise ValueError(f'{self.color} block not visible in RGB image')
        if len(contours) > 1 and cv2.contourArea(contours[1]) > .3*cv2.contourArea(contours[0]):
            raise ValueError(f'Multiple {self.color} targets in RGB image')
        component = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(component, [contours[0]], -1, 255, cv2.FILLED)
        # The lit top corners survive shadows; darker side faces are excluded.
        if self.color == 'purple':
            # Pale lavender changes hue with camera white balance. Estimate its
            # top colour from the brighter half of the selected object only.
            values = hsv[component > 0]
            lit = values[values[:, 2] >= np.median(values[:, 2])]
            hue = float(np.median(lit[:, 0]))
            value = float(np.percentile(values[:, 2], 60))-25
            bright = cv2.inRange(hsv, np.array([hue-6, 18, value]), np.array([hue+10, 110, 255]))
        else:
            bright = cv2.inRange(hsv, np.array(self.top_lower), np.array(self.top_upper))
        points = cv2.findNonZero(cv2.bitwise_and(component, bright))
        if points is None or len(points) < 40:
            raise ValueError(f'{self.color} top surface is not sufficiently visible')
        contour = cv2.convexHull(points)
        corners = cv2.approxPolyDP(contour, .025*cv2.arcLength(contour, True), True).reshape(-1, 2)
        if len(corners) != 4:
            rectangle = cv2.minAreaRect(contour)
            if cv2.contourArea(contour) < .75*rectangle[1][0]*rectangle[1][1]:
                raise ValueError(f'{self.color} top surface is occluded or not rectangular')
            corners = cv2.boxPoints(rectangle)
        height, width = observation.rgb.shape[:2]
        if np.any(corners <= 1) or np.any(corners >= [width-2, height-2]):
            raise ValueError(f'{self.color} target is clipped by the image boundary')
        corners = corners.astype(np.float32)
        lengths = np.linalg.norm(np.roll(corners, -1, axis=0)-corners, axis=1)
        if lengths[0]+lengths[2] < lengths[1]+lengths[3]:
            corners = np.roll(corners, -1, axis=0)
        # A homography preserves the top-face midpoint under perspective.
        H = cv2.getPerspectiveTransform(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), corners)
        local = np.array([[[.1, .5], [.9, .5], [.5, .5]]], np.float32)
        return cv2.perspectiveTransform(local, H)[0].astype(float)
