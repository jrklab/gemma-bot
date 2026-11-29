"""MuJoCo simulations of the robots, behind the same /v1 protocol as the real executors.

On Linux without a display (over SSH, or a headless box), MuJoCo's default renderer (GLFW)
fails: "X11: The DISPLAY environment variable is missing", then "gladLoadGL error". Offscreen
EGL works there, so it's the default when nothing else is chosen (HP-15z, Ubuntu 24.04, Nov 28:
the 6 sim tests that render failed over SSH, and all 21 passed with EGL). Set MUJOCO_GL
yourself to choose another (osmesa, glfw).
"""

import os
import sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
