"""Measure what the converged stack policy ACTUALLY does — does it release?
does the cube stay after release? Evidence for the strict-stacking redesign.

Per episode:
  - run policy until termination (success or timeout)
  - log whether gripper ever opened during the episode
  - THEN force-open the gripper, settle 1.5s, measure final cube A state:
    still on B? toppled? fell?
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "render_local")
sys.path.insert(0, HERE)
SCENE = os.path.join(WORK, "scene.xml")

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from env_lime_stack import LimeStackEnv
import mujoco

env = DummyVecEnv([lambda: LimeStackEnv(SCENE)])
model = SAC.load(os.path.join(HERE, "artifacts_render", "ckpt_stack.zip"), env=env)
real = env.envs[0]

def settle_and_measure():
    """force gripper fully open, settle 1.5s (30 policy-steps worth of physics), measure."""
    real.data.ctrl[real.grip_act_idx] = 0.019
    for _ in range(int(1.5 / 0.002)):
        mujoco.mj_step(real.model, real.data)
    ca = real._cube_state(real.cube_a_qpos, real.cube_a_dof)
    cb = real._cube_state(real.cube_b_qpos, real.cube_b_dof)
    xy = float(np.linalg.norm(ca[0][:2] - cb[0][:2]))
    zdiff = float(ca[0][2] - cb[0][2])
    z_abs = float(ca[0][2])
    # uprightness: z component of cube z-axis (quat w,x,y,z in mujoco order)
    qw, qx, qy, qz = ca[1]
    up = 1 - 2 * (qx * qx + qy * qy)  # z-axis world-z component
    vel = float(np.linalg.norm(ca[2]))
    # stable stack: xy small, one-cube height diff, upright, at rest
    stable = bool(xy < 0.025 and abs(zdiff - real.cube_size) < 0.015 and up > 0.9 and vel < 0.02)
    on_table = bool(z_abs < real.cube_size * 0.7)  # fell down to table level
    return dict(xy=xy, zdiff=zdiff, up=float(up), vel=vel, stable=stable, on_table=on_table)

results = []
N = 10
for ep in range(N):
    obs = env.reset()
    ever_opened = False
    opened_before_success = False
    term_step = None
    succ = False
    grip_cmds = []
    for step in range(real.max_steps + 1):
        act, _ = model.predict(obs, deterministic=True)
        grip_cmds.append(float(act[0][3]))
        obs, r, done, info = env.step(act)
        if act[0][3] > 0.3:
            ever_opened = True
            if not done[0]:
                opened_before_success = True
        if done[0]:
            succ = bool(info[0].get("is_success", False))
            term_step = step
            break
    post = settle_and_measure()
    results.append(dict(ep=ep, succ=succ, term_step=term_step,
                        ever_opened=ever_opened, opened_before_success=opened_before_success,
                        mean_grip=float(np.mean(grip_cmds[-5:])), **post))
    r_ = results[-1]
    print(f"ep{ep}: succ={succ}@{term_step} opened={ever_opened}(before_end={opened_before_success}) "
          f"post-release: stable={post['stable']} xy={post['xy']*1000:.0f}mm zdiff={post['zdiff']*1000:.0f}mm "
          f"up={post['up']:.2f} vel={post['vel']:.3f} on_table={post['on_table']}", flush=True)

n_succ = sum(1 for r_ in results if r_["succ"])
n_stable = sum(1 for r_ in results if r_["stable"])
n_opened = sum(1 for r_ in results if r_["ever_opened"])
print(f"\nSUMMARY: pos-success {n_succ}/{N}, gripper-ever-opened {n_opened}/{N}, STABLE-AFTER-RELEASE {n_stable}/{N}")
print("MEASURE-DONE")
