# Two tilting paddles pass a ball back and forth (mjlab)

`pingpong_pass_task.py` extends the one-paddle PingPong task. There are now **two** paddles, 1 m apart along x, and each
one can **tilt** (roll and pitch) as well as move up and down. The ball is dropped on a random paddle; the policy must
hit it across to the other paddle, which hits it back, and so on, with each bounce peaking at `TARGET_APEX`.

| File | What it is |
|---|---|
| `pingpong_pass_task.py` | The task "PingPong-Pass": paddles, ball, rewards, resets. **Tune this one.** |
| `train.py`, `play.py` | mjlab's own train/play commands, with our task registered first |
| `make_video.py` | Records a movie of a trained policy on the cluster and prints the ball and the pass count |

## Degrees vs radians

MuJoCo XML is in **degrees** by default, so the hinge `range="-30 30"` in the paddle XML means ±30°. Everything at
run time (joint positions, policy actions, observations) is in **radians**: the tilt action scale is
`math.radians(TILT_RANGE_DEG)`. If you change the tilt limit, change only `TILT_RANGE_DEG` (in degrees).

## What the policy sees and does

- **Sees** (28 numbers): ball position, velocity and spin; each paddle's height, roll and pitch, and their speeds; whose
  turn it is (-1 left, +1 right); its last action.
- **Does** (6 numbers): a target height for each paddle, then roll and pitch targets for each paddle. 1.0 means
  `PADDLE_RANGE` (0.3 m) or `TILT_RANGE_DEG` (30°).

## Rewards

| Term | Weight | Pays for |
|---|---|---|
| `pass` | 2.0 | +1 every time the *other* paddle hits the ball (a completed pass), -0.5 if the same paddle hits it twice |
| `apex_height` | 1.0 | the ball's energy matching a bounce to `TARGET_APEX` (same as the one-paddle task) |
| `on_target` | 1.0 | the ball heading for the centre of the paddle whose turn it is (predicted landing point), every step |
| `action_rate` | -0.01 | jerky paddle commands |
| `fell` | -10 | dropping the ball (the episode also ends) |

"Who hit it last" is worked out from the ball alone: its vertical speed flipping from down to up is a hit, and the
paddle on that side of x = 0 is the hitter. `on_target` is the term that teaches aiming. It pays before the policy
ever completes a pass, and pays nothing for bouncing the ball in place.

## Run it (from the `mujoco-hpc` folder, on WSL, VPN on)

Sign in first (`python3 status.py` or `python3 setup.py`), then:

**Check it loads** (short run):
```
python3 runIt.py --gpu --time 00:10:00 --mem 16G --cpus 4 \
  --with 10_pingpong/pingpong_pass_task.py \
  10_pingpong/train.py PingPong-Pass --env.scene.num-envs 64 --agent.max-iterations 20
```

**Train** (1500 iterations by default; this task is slow to converge, give it time):
```
python3 runIt.py --gpu --time 00:45:00 --mem 16G --cpus 4 \
  --with 10_pingpong/pingpong_pass_task.py \
  10_pingpong/train.py PingPong-Pass --env.scene.num-envs 4096
```
For more, add `--agent.max-iterations 3000` and raise `--time` to about `01:30:00`.

**Watch it** (use the checkpoint from your own `runs/` folder, Tab-complete the names):
```
python3 runIt.py --gpu --time 00:10:00 --mem 16G --cpus 4 \
  --with 10_pingpong/pingpong_pass_task.py \
  --with runs/train-XXXXXXXX-XXXXXX/logs/rsl_rl/pingpong_pass/XXXX-XX-XX_XX-XX-XX/model_1499.pt \
  10_pingpong/make_video.py model_1499.pt
```

## What to watch in the training log

- `Episode_Reward/pass` is about 2 × (passes per second). One pass every ~0.75 s at the target height is about 2.6.
- `Episode_Reward/on_target` rises first (it learns to aim), then `pass` follows.
- `Episode_Termination/ball_fell` should drop toward 0.

## Tuning

- **It juggles on one paddle and never passes:** raise the `pass` and `on_target` weights, or lower `apex_height`.
- **It passes but the ball flies over the other paddle:** lower `TILT_RANGE_DEG` (about 8° is enough for 1 m) or
  tighten `LAND_SIGMA`.
- **Too hard to get started:** bring the paddles closer (`GAP = 0.7`) and widen `LAND_SIGMA`, then go back up.
- **Paddles shake or overshoot the angle:** raise `TILT_KD`, or make the `action_rate` weight more negative.
