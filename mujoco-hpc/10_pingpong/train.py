"""Train the PingPong-Pass task. Same as mjlab's own `train`, but it registers our task first.

    python train.py PingPong-Pass --env.scene.num-envs 4096
"""
import sys

import pingpong_pass_task  # noqa: F401  (registers "PingPong-Pass")
from mjlab.scripts.train import main

if __name__ == "__main__":
  sys.exit(main())
