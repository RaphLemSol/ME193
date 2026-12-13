"""mjlab task: two tilting paddles pass a bouncing ball back and forth.

Same ball as the single-paddle PingPong task (and 08_demo.py). Now there are two paddles, one at x = -GAP/2 ("left")
and one at x = +GAP/2 ("right"). Each one can move up and down AND tilt (roll about x, pitch about y). A paddle that
is tilted toward the other one sends the ball across: the bounce leaves along the paddle's normal. The policy has to
hit the ball at the right moment, speed and angle so it lands on the other paddle, at the target height, over and over.

The ball is dropped onto a random paddle at the start. That paddle must send it across; after that, whichever paddle
hit it last must not be the one that hits it next.

ANGLES: MuJoCo XML is in DEGREES by default (<compiler angle="degree">), so the hinge `range` below is written in
degrees. Everything at run time (joint positions, policy actions, observations) is in RADIANS. TILT_RANGE_DEG is
converted with math.radians() where it is used as an action scale.

Importing this file registers the task "PingPong-Pass" (see train.py / play.py / make_video.py next to it).
Everything you will want to tune is in the constants block and the reward weights.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.actuator import BuiltinPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import action_rate_l2, last_action, reset_root_state_uniform, time_out
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# ---- constants you may want to change ----------------------------------------------------------------
GAP = 1.0                   # m between the two paddle centres (paddles are 0.5 m across, so 0.5 m of air between them)
TARGET_APEX = 1.2           # m; height of the ball's centre at the top of each bounce (the paddles rest at 0.5 m)
PADDLE_Z = 0.5              # m; paddle height when the policy asks for 0
PADDLE_RANGE = 0.3          # m; each paddle can move this far up or down; a policy output of 1.0 means this
TILT_RANGE_DEG = 30.0       # DEGREES; each paddle can roll and pitch this far; a policy output of 1.0 means this.
                            # About 8 degrees of pitch is enough to send a ball 1 m across.
BALL_RADIUS = 0.1           # m; same ball as 08_demo.py
BALL_MASS = 0.2             # kg
BALL_SOLREF = "-20000 -10"  # contact stiffness and damping, same as 08_demo.py. Less damping = bouncier.
PADDLE_MASS = 2.0           # kg
PADDLE_KP = 2000.0          # N/m   how hard each paddle's lift motor pulls it toward the height it was told
PADDLE_KD = 100.0           # N*s/m damping, so the paddle settles without ringing
PADDLE_FORCE_LIMIT = 300.0  # N
TILT_KP = 40.0              # N*m/rad  how hard the tilt motors pull toward the angle they were told
TILT_KD = 2.0               # N*m*s/rad
TILT_TORQUE_LIMIT = 20.0    # N*m; enough to hold the angle when the ball lands off-centre
DROP_HEIGHT = 1.2           # m; the ball starts here, above one of the paddles
DROP_JITTER = 0.03          # m; the ball starts up to this far off-centre in x and y
FALL_BELOW = 0.05           # m; the episode ends if the ball drops this far below the paddle on its side
APEX_SIGMA = 0.15           # m; the apex reward falls to 0.37 at this distance from TARGET_APEX
LAND_SIGMA = 0.15           # m; the on_target reward falls to 0.37 when the ball is headed this far off the target centre
EPISODE_S = 10.0
# -------------------------------------------------------------------------------------------------------

GRAVITY = 9.81
HIT_SPEED = 0.5             # m/s; a "hit" is the ball's vertical speed flipping from below -this to above +this

_BALL_XML = f"""
<mujoco>
  <worldbody>
    <body name="ball">
      <freejoint name="ball_free"/>
      <geom name="ball_geom" type="sphere" size="{BALL_RADIUS}" mass="{BALL_MASS}" rgba="1 .3 .2 1" solref="{BALL_SOLREF}"/>
    </body>
  </worldbody>
</mujoco>
"""


def _paddle_xml(side: str, x: float, rgba: str) -> str:
  # One paddle: slide up/down, then roll (about x) and pitch (about y) around the paddle's centre.
  # The hinge range is in DEGREES (MuJoCo's XML default). Positive pitch tips the paddle's face toward +x.
  return f"""
    <body name="{side}_paddle" pos="{x} 0 0">
      <joint name="{side}_lift" type="slide" axis="0 0 1" range="{-PADDLE_RANGE} {PADDLE_RANGE}"/>
      <joint name="{side}_roll" type="hinge" axis="1 0 0" range="{-TILT_RANGE_DEG} {TILT_RANGE_DEG}" armature="0.01"/>
      <joint name="{side}_pitch" type="hinge" axis="0 1 0" range="{-TILT_RANGE_DEG} {TILT_RANGE_DEG}" armature="0.01"/>
      <geom name="{side}_paddle_geom" type="cylinder" size=".25 .02" mass="{PADDLE_MASS}" rgba="{rgba}" solref="{BALL_SOLREF}"/>
    </body>"""


# Both paddles are one entity. Its base is set to PADDLE_Z by mjlab; each paddle's joints move it from there.
_PADDLES_XML = f"""
<mujoco>
  <worldbody>
    <body name="paddles">
      {_paddle_xml("left", -GAP / 2, ".2 .6 .3 1")}
      {_paddle_xml("right", GAP / 2, ".2 .3 .7 1")}
    </body>
  </worldbody>
</mujoco>
"""

_PADDLES = SceneEntityCfg("paddles")
_PADDLE_X = (-GAP / 2, GAP / 2)   # index 0 = left, 1 = right


def _ball_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(_BALL_XML),
    init_state=EntityCfg.InitialStateCfg(pos=(-GAP / 2, 0.0, DROP_HEIGHT)),   # serve_ball picks the side at reset
  )


def _paddles_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(_PADDLES_XML),
    init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, PADDLE_Z), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        BuiltinPdActuatorCfg(
          target_names_expr=(".*_lift",), stiffness=PADDLE_KP, damping=PADDLE_KD, effort_limit=PADDLE_FORCE_LIMIT
        ),
        BuiltinPdActuatorCfg(
          target_names_expr=(".*_roll", ".*_pitch"), stiffness=TILT_KP, damping=TILT_KD, effort_limit=TILT_TORQUE_LIMIT
        ),
      ),
    ),
  )


# ---- who hit the ball last ------------------------------------------------------------------------------


class _Rally:
  """Remembers, for every env, which paddle hit the ball last, so we know which one should hit it next.

  A hit is spotted from the ball alone: gravity can only make it fall faster, so its vertical speed going from
  downward to upward means a paddle hit it. The paddle on the ball's side of x = 0 is the one that did.
  """

  def __init__(self, env: ManagerBasedRlEnv):
    n = env.num_envs
    self.last_hitter = torch.full((n,), -1, dtype=torch.long, device=env.device)   # -1 none yet, 0 left, 1 right
    self.falling = torch.zeros(n, dtype=torch.bool, device=env.device)
    self.passes = torch.zeros(n, dtype=torch.long, device=env.device)               # good passes this episode
    self.lift_ids = env.scene["paddles"].find_joints(("left_lift", "right_lift"), preserve_order=True)[0]
    self.paddle_x = torch.tensor(_PADDLE_X, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice) -> None:
    self.last_hitter[env_ids] = -1
    self.falling[env_ids] = False
    self.passes[env_ids] = 0

  def update(self, env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Call once per step. Returns (good pass this step, same paddle hit it twice this step), as floats."""
    vz = env.scene["ball"].data.root_link_lin_vel_w[:, 2]
    self.falling |= vz < -HIT_SPEED
    hit = self.falling & (vz > HIT_SPEED)
    hitter = (_ball_pos(env)[:, 0] > 0).long()
    good = hit & (self.last_hitter == 1 - hitter)
    again = hit & (self.last_hitter == hitter)
    self.last_hitter = torch.where(hit, hitter, self.last_hitter)
    self.falling &= ~hit
    self.passes += good.long()
    return good.float(), again.float()

  def target(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Index of the paddle that should hit the ball next: the other one, or before any hit the one under the ball."""
    under_ball = (_ball_pos(env)[:, 0] > 0).long()
    return torch.where(self.last_hitter >= 0, 1 - self.last_hitter, under_ball)


def _rally(env: ManagerBasedRlEnv) -> _Rally:
  """The one _Rally for this env, shared by the rewards and the observations."""
  if not hasattr(env, "_pingpong_rally"):
    env._pingpong_rally = _Rally(env)
  return env._pingpong_rally


# ---- observations and rewards ----------------------------------------------------------------------------


def _ball_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Ball position relative to this env's origin, [num_envs, 3]."""
  return env.scene["ball"].data.root_link_pos_w - env.scene.env_origins


def _paddle_z(env: ManagerBasedRlEnv) -> torch.Tensor:
  """World height of each paddle's centre, [num_envs, 2] (left, right). The paddle face is 0.02 m above this."""
  return PADDLE_Z + env.scene["paddles"].data.joint_pos[:, _rally(env).lift_ids]


def ball_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  """[ball x y, ball height above PADDLE_Z, ball velocity (3), ball spin (3)]. Shape [num_envs, 9]."""
  ball = env.scene["ball"].data
  pos = _ball_pos(env)
  pos[:, 2] -= PADDLE_Z
  return torch.cat([pos, ball.root_link_lin_vel_w, ball.root_link_ang_vel_w], dim=-1)


def paddle_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Every paddle joint's position and speed (lift in m, roll and pitch in radians). Shape [num_envs, 12]."""
  paddles = env.scene["paddles"].data
  return torch.cat([paddles.joint_pos, paddles.joint_vel], dim=-1)


def whose_turn(env: ManagerBasedRlEnv) -> torch.Tensor:
  """-1 if the left paddle should hit the ball next, +1 for the right. Shape [num_envs, 1]."""
  return (2 * _rally(env).target(env) - 1).float()[:, None]


def apex_estimate(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Height the ball would peak at if nothing touched it: z + vz^2 / (2 g). Its energy as a height."""
  z = _ball_pos(env)[:, 2]
  vz = env.scene["ball"].data.root_link_lin_vel_w[:, 2]
  return z + torch.square(vz) / (2 * GRAVITY)


def apex_height(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Reward in (0, 1]: 1 when the ball's energy matches a bounce to TARGET_APEX. Same as the one-paddle task."""
  return torch.exp(-torch.square((apex_estimate(env) - TARGET_APEX) / APEX_SIGMA))


def landing_point(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Where (x, y) the ball will come down to the height of the paddle that should hit it next. [num_envs, 2].

  Flight time to fall to height zc from z with upward speed vz: t = (vz + sqrt(vz^2 + 2 g (z - zc))) / g.
  """
  pos = _ball_pos(env)
  vel = env.scene["ball"].data.root_link_lin_vel_w
  target = _rally(env).target(env)
  zc = _paddle_z(env).gather(1, target[:, None])[:, 0] + 0.02 + BALL_RADIUS
  vz = vel[:, 2]
  t = (vz + torch.sqrt(torch.clamp(torch.square(vz) + 2 * GRAVITY * (pos[:, 2] - zc), min=0.0))) / GRAVITY
  return pos[:, :2] + vel[:, :2] * t[:, None]


def on_target(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Reward in (0, 1]: 1 when the ball is headed for the centre of the paddle whose turn it is.

  Pays every step, so the policy learns to aim long before it ever completes a pass. Bouncing the ball in place on
  one paddle scores 0 here (after the hit, the target is the other paddle), so the apex reward alone is not enough.
  """
  rally = _rally(env)
  land = landing_point(env)
  dx = land[:, 0] - rally.paddle_x[rally.target(env)]
  return torch.exp(-(torch.square(dx) + torch.square(land[:, 1])) / LAND_SIGMA**2)


class pass_ball:
  """+1 for every good pass (the ball hit by the other paddle than last time), -0.5 when the same paddle hits twice.

  Rewards are multiplied by the step time (0.01 s), so the value is divided by it here: the weight is then simply
  the reward for one pass. This term also keeps the _Rally bookkeeping up to date, so leave it in (weight != 0).
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.rally = _rally(env)

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    good, again = self.rally.update(env)
    return (good - 0.5 * again) / env.step_dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.rally.reset(slice(None) if env_ids is None else env_ids)


def ball_fell(env: ManagerBasedRlEnv) -> torch.Tensor:
  """True once the ball is below the paddle on its side (missed, rolled off, or dropped between the paddles)."""
  pos = _ball_pos(env)
  side = (pos[:, 0] > 0).long()
  return pos[:, 2] < _paddle_z(env).gather(1, side[:, None])[:, 0] - FALL_BELOW


def fell_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.termination_manager.terminated.float() * ball_fell(env).float()


def serve_ball(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  """Reset event: hold the ball still at DROP_HEIGHT over a random paddle (left or right), a little off-centre."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  n = len(env_ids)
  side = torch.randint(0, 2, (n,), device=env.device)
  state = torch.zeros(n, 13, device=env.device)     # position (3), quaternion w x y z (4), velocity (6)
  state[:, 0] = torch.tensor(_PADDLE_X, device=env.device)[side]
  state[:, 0:2] += (torch.rand(n, 2, device=env.device) * 2 - 1) * DROP_JITTER
  state[:, 2] = DROP_HEIGHT
  state[:, 0:3] += env.scene.env_origins[env_ids]
  state[:, 3] = 1.0
  env.scene["ball"].write_root_state_to_sim(state, env_ids=env_ids)


# ---- environment ----------------------------------------------------------------------------------------


def pingpong_pass_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  actor_terms = {
    "ball": ObservationTermCfg(func=ball_state),
    "paddles": ObservationTermCfg(func=paddle_state),
    "whose_turn": ObservationTermCfg(func=whose_turn),
    "last_action": ObservationTermCfg(func=last_action),
  }
  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
    "critic": ObservationGroupCfg({**actor_terms}),
  }

  # policy outputs, 6 in all: [left lift, right lift] then [left roll, left pitch, right roll, right pitch]
  actions: dict[str, ActionTermCfg] = {
    "lift": JointPositionActionCfg(
      entity_name="paddles", actuator_names=(".*_lift",), scale=PADDLE_RANGE, use_default_offset=True
    ),
    "tilt": JointPositionActionCfg(
      entity_name="paddles",
      actuator_names=(".*_roll", ".*_pitch"),
      scale=math.radians(TILT_RANGE_DEG),     # joint targets are in RADIANS
      use_default_offset=True,
    ),
  }

  events = {
    # the paddles are a fixed-base entity: this reset is what places them (and every copy) in the world
    "reset_paddles": EventTermCfg(
      func=reset_root_state_uniform, mode="reset", params={"pose_range": {}, "asset_cfg": _PADDLES}
    ),
    "serve_ball": EventTermCfg(func=serve_ball, mode="reset"),
  }

  rewards = {
    "pass": RewardTermCfg(func=pass_ball, weight=2.0),       # first: it updates who hit last for the terms below
    "apex_height": RewardTermCfg(func=apex_height, weight=1.0),
    "on_target": RewardTermCfg(func=on_target, weight=1.0),
    "action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.01),
    "fell": RewardTermCfg(func=fell_penalty, weight=-10.0),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
    "ball_fell": TerminationTermCfg(func=ball_fell),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"ball": _ball_cfg(), "paddles": _paddles_cfg()},
      num_envs=1,
      env_spacing=3.0,
    ),
    observations=observations,
    actions=actions,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.WORLD,
      distance=3.5,
      elevation=-10.0,
      azimuth=90.0,           # looking along +y, so the ball crosses the screen left to right
      lookat=(0.0, 0.0, 0.8),
    ),
    sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.002)),
    decimation=5,
    episode_length_s=1e10 if play else EPISODE_S,
  )


def pingpong_pass_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(128, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=(128, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="pingpong_pass",
    logger="tensorboard",           # the default, wandb, needs an account and a login
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=1500,            # passing takes much longer to learn than bouncing in place
  )


register_mjlab_task(
  task_id="PingPong-Pass",
  env_cfg=pingpong_pass_env_cfg(),
  play_env_cfg=pingpong_pass_env_cfg(play=True),
  rl_cfg=pingpong_pass_ppo_runner_cfg(),
)
