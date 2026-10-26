"""Display ZED left-RGB and colorized depth frames.

Run from the LeRobot virtual environment:
    python scripts/zed_rgb_depth_viewer.py
Press q or Esc to exit.
"""

import _bootstrap  # Use the local feeding package and patched LeRobot checkout.

import cv2
import numpy as np
import pyzed.sl as sl


def as_bgr(image: np.ndarray) -> np.ndarray:
    """Convert a ZED image to a 3-channel OpenCV image."""
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


zed = sl.Camera()
init = sl.InitParameters()
init.camera_resolution = sl.RESOLUTION.HD720
init.camera_fps = 30
init.depth_mode = sl.DEPTH_MODE.PERFORMANCE
init.coordinate_units = sl.UNIT.METER

error = zed.open(init)
if error != sl.ERROR_CODE.SUCCESS:
    raise RuntimeError(f"Could not open ZED: {error}")

runtime = sl.RuntimeParameters()
left = sl.Mat()
depth_display = sl.Mat()
depth_measure = sl.Mat()

print("ZED RGB + depth started. Press q or Esc to exit.")

try:
    while zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
        zed.retrieve_image(left, sl.VIEW.LEFT)
        zed.retrieve_image(depth_display, sl.VIEW.DEPTH)
        zed.retrieve_measure(depth_measure, sl.MEASURE.DEPTH)

        left_image = as_bgr(left.get_data())
        depth_image = as_bgr(depth_display.get_data())

        # Print the center distance in meters when it is valid.
        depth_data = depth_measure.get_data()
        center_y, center_x = depth_data.shape[0] // 2, depth_data.shape[1] // 2
        center_distance = float(depth_data[center_y, center_x])
        if np.isfinite(center_distance):
            cv2.putText(
                depth_image,
                f"center: {center_distance:.2f} m",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
            )

        combined = np.hstack((left_image, depth_image))
        cv2.imshow("ZED RGB | Depth", combined)

        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
finally:
    zed.close()
    cv2.destroyAllWindows()
