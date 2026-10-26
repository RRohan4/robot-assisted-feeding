from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_DIR = PROJECT_ROOT / "config" / "calibration"
WRIST_CALIBRATION = CALIBRATION_DIR / "wrist_camera_calibration.json"
WRIST_JOINT_OFFSETS = CALIBRATION_DIR / "wrist_joint_offsets.json"
