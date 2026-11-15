"""Does the arm, carried at the hover height over the reach point, show in the front camera?
One front frame folded, one at the hover; both saved next to this script. Folds at the end."""


from gemma_bot.brain import actions, params as prm, paths
from gemma_bot.brain.common.arm import Arm
from gemma_bot.brain.common.robot import Robot
from gemma_bot.brain.geometry import Geometry
from gemma_bot.brain.primitives import Skills

HERE = paths.RUNS / "check"  # the frames go here
HERE.mkdir(parents=True, exist_ok=True)
robot = Robot()
with robot:
    arm = Arm(robot)
    sk = Skills(robot, arm, Geometry.load())
    try:
        (HERE / "carry_folded_front.jpg").write_bytes(sk.frame("front"))
        print("hover", actions.hover_at(sk, prm.HOVER_HEIGHT_M))
        (HERE / "carry_hover_front.jpg").write_bytes(sk.frame("front"))
    finally:
        arm.reset()
print("saved", HERE / "carry_folded_front.jpg", HERE / "carry_hover_front.jpg")
