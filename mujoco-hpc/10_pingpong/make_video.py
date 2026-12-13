"""Record a video of a trained PingPong-Pass policy. Made for the cluster, which has no screen.

    python3 runIt.py --gpu --time 00:10:00 --mem 16G --cpus 4 \
      --with 10_pingpong/pingpong_pass_task.py \
      --with runs/<your run>/logs/rsl_rl/pingpong_pass/<date folder>/model_1499.pt \
      10_pingpong/make_video.py model_1499.pt

runIt.py brings the .mp4 home to ./runs/ and opens it. (mjlab's own play.py also records a video, but then opens a
web viewer that never exits on a machine without a screen.)
"""
import math
import sys
from dataclasses import asdict
from pathlib import Path

import torch

import pingpong_pass_task  # noqa: F401  (registers "PingPong-Pass")
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder

TASK = "PingPong-Pass"
STEPS = 1000         # about 10 seconds (one policy step is 0.01 s)

if len(sys.argv) != 2:
  sys.exit("usage: make_video.py model_1499.pt")
checkpoint = Path(sys.argv[1])

configure_torch_backends()
device = "cuda:0" if torch.cuda.is_available() else "cpu"
env_cfg = load_env_cfg(TASK, play=True)
env_cfg.scene.num_envs = 1
env_cfg.viewer.width, env_cfg.viewer.height = 640, 480
agent_cfg = load_rl_cfg(TASK)

env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
env = VideoRecorder(env, video_folder=".", step_trigger=lambda step: step == 0, video_length=STEPS, disable_logger=True)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device=device)
runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
policy = runner.get_inference_policy(device=device)

base = env.unwrapped
ball = base.scene["ball"]
paddles = base.scene["paddles"]
print("  second   ball x   ball z   passes   left pitch   right pitch (deg)")
obs = env.get_observations()
with torch.no_grad():
  for step in range(STEPS):
    obs = env.step(policy(obs))[0]
    if step % 50 == 49:   # twice a second
      x, _, z = (ball.data.root_link_pos_w[0] - base.scene.env_origins[0]).tolist()
      pitch = dict(zip(paddles.joint_names, paddles.data.joint_pos[0].tolist()))
      passes = base._pingpong_rally.passes[0].item()
      print(f"  {(step + 1) / 100:6.1f}  {x:7.2f}  {z:7.2f}  {passes:6d}  "
            f"{math.degrees(pitch['left_pitch']):10.1f}  {math.degrees(pitch['right_pitch']):11.1f}")
env.close()
print("wrote the video (an .mp4 next to this script)")
