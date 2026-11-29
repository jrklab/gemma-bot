"""Loaded before the test modules: the sim package first, so its renderer default (MUJOCO_GL=egl
on Linux without a display, gemma_bot/so101_sim/__init__.py) is set before any test imports
mujoco, which reads it then (test_piper_sim.py imports mujoco first)."""

import gemma_bot.so101_sim  # noqa: F401
