"""Use headless rendering before any test module imports MuJoCo."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
