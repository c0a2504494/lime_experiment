"""Retry-chain rollout: stack policy fumbles -> grasp policy re-picks -> resume stacking.
State machine over two learned policies in ONE continuous episode (no resets).
Records qpos frames + mode transitions into render_local/traj_chain.npz.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "render_local")
sys.path.insert(0, HERE)
SCENE = os.path.join(WORK, "scene.xml")

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from env_lime_stack_strict import LimeStackStrictEnv

HALF = 0.0285

def run_chain(seed, max_steps=600):
    np.random.seed(seed * 1000 + 7)  # deterministic obs-noise stream per seed (scan-order independent)
    env = LimeStackStrictEnv(SCENE, spawn_mode='polar', random_yaw=False, diverse_init=True)  # expansion distribution
    vec = DummyVecEnv([lambda: LimeStackStrictEnv(SCENE, spawn_mode='polar', random_yaw=False, diverse_init=True)])  # shell
    grasp = SAC.load(os.path.join(HERE, "artifacts_render", "ckpt_grasp.zip"), env=vec)
    stack = SAC.load(os.path.join(HERE, "artifacts_render", "ckpt_strict_x.zip"), env=vec)
    obs, _ = env.reset(seed=seed)
    ca, cb = env.cube_a_qpos, env.cube_b_qpos

    # FULL CHAIN: put cube A back on the table at a valid position (both cubes start free)
    import mujoco as _mj
    rng = np.random.RandomState(seed * 7 + 1)
    bpos0 = env.data.qpos[cb:cb + 3].copy()
    half = env.cube_size / 2.0
    for _try in range(200):
        x = rng.uniform(0.13, 0.22)
        y = rng.uniform(-0.12, 0.12)
        if np.hypot(x - bpos0[0], y - bpos0[1]) > 0.08:
            break
    env.data.qpos[ca:ca + 7] = [x, y, half + 0.0002, 1, 0, 0, 0]
    env.data.qvel[env.cube_a_dof:env.cube_a_dof + 6] = 0
    # CRITICAL: strict-env init leaves arm in pinch pose + closed gripper (it was holding A).
    # Grasp policy trained from HOME pose + OPEN gripper — restore that exact init state.
    env.data.qpos[env.arm_qpos_adr] = env._home_key_qpos
    env.data.qpos[env.grip_qpos_adr] = [0.019, 0.019]
    env.data.qvel[env.arm_qpos_adr] = 0
    env.data.ctrl[env.arm_act_idx] = env._home_key_qpos
    env.data.ctrl[env.grip_act_idx] = 0.019
    _mj.mj_forward(env.model, env.data)
    # let cube settle onto table
    for _ in range(10):
        _mj.mj_step(env.model, env.data)

    mode = "GRASP"  # full chain: start by grasping cube A off the table
    frames, modes = [], []
    events = []
    success_step = None
    release_step = None  # post-release verification timer (user design: verify AFTER full attempt)
    goal_stack = env._desired_goal.copy()

    for step in range(max_steps):
        az = env.data.qpos[ca + 2]
        bz = env.data.qpos[cb + 2]
        bpos = env.data.qpos[cb:cb + 3]
        apos = env.data.qpos[ca:ca + 3]
        xy = np.hypot(apos[0] - bpos[0], apos[1] - bpos[1])
        zdiff = az - bz
        grip = float(np.atleast_1d(env.data.qpos[env.grip_qpos_adr])[0])
        on_table = az < 0.035  # cube resting on table (half=28.5mm + margin)

        # --- strict success check (placement complete): use env's own check
        if env._check_success() if hasattr(env, "_check_success") else False:
            pass

        # --- mode transitions ----------------------------------------------
        if mode == "STACK":
            # release detection: gripper opened while stacking — placement attempt has happened
            if grip > 0.010 and release_step is None:
                release_step = step
                events.append((step, "RELEASE"))
            # fumble detection: cube on the table AND far from B-top target zone
            stacked = xy < 0.025 and abs(zdiff - 0.057) < 0.015
            if on_table and not stacked:
                mode = "RETURN"
                events.append((step, "FUMBLE->RETURN"))
            elif release_step is not None and step - release_step > 40 and not stacked:
                # post-release verification: 2s grace to settle; still not strict-success
                # (loop would have broken) => imperfect placement — retry regardless of
                # where the cube ended up (table, tilted on B, off-center but stable)
                mode = "RETURN"
                events.append((step, "VERIFYFAIL->RETURN"))
        elif mode == "RETURN":
            # wait until joints close to home, then activate grasp policy
            jq = env.data.qpos[env.arm_qpos_adr]
            if np.max(np.abs(jq - env._home_key_qpos)) < 0.06:
                mode = "GRASP"
                events.append((step, "RETURN->GRASP"))
        elif mode == "GRASP":
            # holding detection: cube lifted well off table while gripper closed
            if az > 0.06 and grip < 0.005:
                mode = "STACK"
                release_step = None
                events.append((step, "REGRASP->STACK"))

        # --- goal injection per mode ----------------------------------------
        if mode == "GRASP":
            env._desired_goal = apos + np.array([0, 0, 0.08])
        else:
            env._desired_goal = bpos + np.array([0, 0, 0.057])

        if mode == "RETURN":
            # joint-space scripted return, bt-faithful home reset — bypass policy action
            import mujoco as _mj
            home = env._home_key_qpos
            cur = env.data.ctrl[env.arm_act_idx].copy()
            delta = home - cur
            env.data.ctrl[env.arm_act_idx] = cur + np.clip(delta, -0.05, 0.05)
            env.data.ctrl[env.grip_act_idx] = 0.019  # open
            for _ in range(env.frame_skip):
                _mj.mj_step(env.model, env.data)
            info = {}
        else:
            obs = env.make_obs()
            pol = grasp if mode == "GRASP" else stack
            act, _ = pol.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
        frames.append(env.data.qpos.copy())
        modes.append(1 if mode == "GRASP" else 0)

        # success: strict check via env internals
        if info.get("is_success"):
            success_step = step
            # keep recording a bit so release is visible, then stop
            for _ in range(25):
                obs2 = env.make_obs()
                act2, _ = stack.predict(obs2, deterministic=True)
                env.step(act2)
                frames.append(env.data.qpos.copy())
                modes.append(0)
            break
    env.close()
    return np.array(frames), np.array(modes), events, success_step


out = {}
results = []
for seed in range(16):
    frames, modes, events, succ = run_chain(seed)
    results.append((seed, frames, modes, events, succ))
    nretry = sum(1 for _, e in events if "FUMBLE" in e)
    print("scan seed=%d success@%s retries=%d events=%s" % (seed, succ, nretry, [e for _, e in events]), flush=True)
nw = sum(1 for r in results if r[4] is not None)
print("CHAIN-SCORE: %d/16 eventual success" % nw, flush=True)
wins = [r for r in results if r[4] is not None]
retrywins = [r for r in wins if any("FUMBLE" in e for _, e in r[3])]
pool = (retrywins[:1] + wins[:2]) if retrywins else wins[:3]
pool = pool if pool else sorted(results, key=lambda r: -len(r[3]))[:3]
for ep, (seed, frames, modes, events, succ) in enumerate(pool[:3]):
    out[f"ep{ep}"] = frames
    out[f"ep{ep}_modes"] = modes
    out[f"ep{ep}_success"] = np.array([1 if succ is not None else 0])
    print("picked ep%d seed=%d success@%s" % (ep, seed, succ), flush=True)
np.savez(os.path.join(WORK, "traj_chain.npz"), **out)
print("CHAIN-ROLLOUT-DONE", flush=True)
