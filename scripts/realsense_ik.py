"""Launch the retained RealSense IK experiment."""
import runpy
import _bootstrap

if __name__ == "__main__":
    runpy.run_path(str(_bootstrap.PROJECT_ROOT / "experiments/realsense_ik.py"), run_name="__main__")
