"""Watch a trained PingPong-Pass policy (or a dummy one). Same as mjlab's `play`, with our task registered.

    python play.py PingPong-Pass --agent zero          # paddles stay flat: checks the scene loads
    python play.py PingPong-Pass --agent random        # random paddle moves
    python play.py PingPong-Pass --checkpoint-file logs/rsl_rl/pingpong_pass/<run>/model_1499.pt
"""
import sys

import pingpong_pass_task  # noqa: F401  (registers "PingPong-Pass")
from mjlab.scripts.play import main

if __name__ == "__main__":
  sys.exit(main())
