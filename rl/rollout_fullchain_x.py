"""Full-chain rollout with grasp_x + synchronized CARRY handoff + stack_strict_x + retry."""
import os, sys
import numpy as np
import mujoco as _mj

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "render_local")
sys.path.insert(0, HERE)
SCENE = os.path.join(WORK, "scene.xml")

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from env_lime_stack_strict import LimeStackStrictEnv
from env_lime_stack import CARRY_POSE

SETTLE_STEPS = 4   # 0.2s grip seating before carry lift
INTERP_STEPS = 16  # 0.8s synchronized joint-space interpolation to CARRY_POSE


def run_chain(env, grasp, stack, seed, true_a_yaw=False, max_steps=600):
    np.random.seed(seed * 1000 + 7)
    obs, _ = env.reset(seed=seed)
    ca, cb = env.cube_a_qpos, env.cube_b_qpos

    rng = np.random.RandomState(seed * 7 + 1)
    bpos0 = env.data.qpos[cb:cb + 3].copy()
    half = env.cube_size / 2.0
    for _try in range(200):
        x = rng.uniform(0.13, 0.22)
        y = rng.uniform(-0.12, 0.12)
        if np.hypot(x - bpos0[0], y - bpos0[1]) > 0.08:
            break
    if true_a_yaw:
        ya = rng.uniform(0.0, 2.0 * np.pi)
        aq = [np.cos(ya / 2.0), 0.0, 0.0, np.sin(ya / 2.0)]
    else:
        aq = [1, 0, 0, 0]
    env.data.qpos[ca:ca + 7] = [x, y, half + 0.0002] + aq
    env.data.qvel[env.cube_a_dof:env.cube_a_dof + 6] = 0
    env.data.qpos[env.arm_qpos_adr] = env._home_key_qpos
    env.data.qpos[env.grip_qpos_adr] = [0.019, 0.019]
    env.data.qvel[env.arm_qpos_adr] = 0
    env.data.ctrl[env.arm_act_idx] = env._home_key_qpos
    env.data.ctrl[env.grip_act_idx] = 0.019
    _mj.mj_forward(env.model, env.data)
    for _ in range(10):
        _mj.mj_step(env.model, env.data)

    mode = "GRASP"
    frames, modes, events = [], [], []
    success_step = None
    release_step = None
    carry_step = 0
    carry_q0 = None

    for step in range(max_steps):
        az = env.data.qpos[ca + 2]
        bz = env.data.qpos[cb + 2]
        bpos = env.data.qpos[cb:cb + 3]
        apos = env.data.qpos[ca:ca + 3]
        xy = np.hypot(apos[0] - bpos[0], apos[1] - bpos[1])
        zdiff = az - bz
        grip = float(np.atleast_1d(env.data.qpos[env.grip_qpos_adr])[0])
        on_table = az < 0.035

        if mode == "STACK":
            if grip > 0.010 and release_step is None:
                release_step = step
                events.append((step, "RELEASE"))
            stacked = xy < 0.025 and abs(zdiff - 0.057) < 0.015
            if on_table and not stacked:
                mode = "RETURN"
                events.append((step, "FUMBLE->RETURN"))
            elif release_step is not None and step - release_step > 40 and not stacked:
                mode = "RETURN"
                events.append((step, "VERIFYFAIL->RETURN"))
        elif mode == "RETURN":
            jq = env.data.qpos[env.arm_qpos_adr]
            if np.max(np.abs(jq - env._home_key_qpos)) < 0.06:
                mode = "GRASP"
                events.append((step, "RETURN->GRASP"))
        elif mode == "CARRY":
            if on_table:
                mode = "RETURN"
                events.append((step, "CARRYDROP->RETURN"))
            elif carry_step >= SETTLE_STEPS + INTERP_STEPS:
                mode = "STACK"
                release_step = None
                events.append((step, "CARRY->STACK"))
        elif mode == "GRASP":
            if az > 0.065 and grip < 0.005:
                mode = "CARRY"
                carry_step = 0
                carry_q0 = env.data.ctrl[env.arm_act_idx].copy()
                events.append((step, "GRASP->CARRY"))

        if mode == "GRASP":
            env._desired_goal = apos + np.array([0, 0, 0.08])
        else:
            env._desired_goal = bpos + np.array([0, 0, 0.057])

        if mode == "RETURN":
            home = env._home_key_qpos
            cur = env.data.ctrl[env.arm_act_idx].copy()
            env.data.ctrl[env.arm_act_idx] = cur + np.clip(home - cur, -0.05, 0.05)
            env.data.ctrl[env.grip_act_idx] = 0.019
            for _ in range(env.frame_skip):
                _mj.mj_step(env.model, env.data)
            info = {}
        elif mode == "CARRY":
            env.data.ctrl[env.grip_act_idx] = -0.010
            if carry_step < SETTLE_STEPS:
                env.data.ctrl[env.arm_act_idx] = carry_q0
                for _ in range(env.frame_skip):
                    _mj.mj_step(env.model, env.data)
            else:
                k0 = (carry_step - SETTLE_STEPS) * env.frame_skip
                total_p = INTERP_STEPS * env.frame_skip
                for sub in range(env.frame_skip):
                    alpha = min(1.0, (k0 + sub + 1) / total_p)
                    env.data.ctrl[env.arm_act_idx] = carry_q0 + (CARRY_POSE - carry_q0) * alpha
                    _mj.mj_step(env.model, env.data)
            carry_step += 1
            info = {}
        else:
            obs = env.make_obs()
            pol = grasp if mode == "GRASP" else stack
            act, _ = pol.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)

        frames.append(env.data.qpos.copy())
        modes.append(1 if mode == "GRASP" else (2 if mode == "CARRY" else 0))

        if info.get("is_success"):
            success_step = step
            for _ in range(25):
                obs2 = env.make_obs()
                act2, _ = stack.predict(obs2, deterministic=True)
                env.step(act2)
                frames.append(env.data.qpos.copy())
                modes.append(0)
            break
    return np.array(frames), np.array(modes), events, success_step


if __name__ == "__main__":
    vec = DummyVecEnv([lambda: LimeStackStrictEnv(SCENE, spawn_mode='polar', random_yaw=True, diverse_init=True)])
    grasp = SAC.load(os.path.join(HERE, "artifacts_render", "ckpt_grasp_x.zip"), env=vec)
    stack = SAC.load(os.path.join(HERE, "artifacts_render", "ckpt_strict_x.zip"), env=vec)
    env = LimeStackStrictEnv(SCENE, spawn_mode='polar', random_yaw=True, diverse_init=True)

    # Record the exact 3 seeds that failed before (0, 3, 4) for clean before/after video
    out = {}
    for ep, sd in enumerate([4, 3, 0]):
        frames, modes, events, succ = run_chain(env, grasp, stack, sd, true_a_yaw=False)
        out[f"ep{ep}"] = frames
        out[f"ep{ep}_modes"] = modes
        out[f"ep{ep}_success"] = np.array([1 if succ is not None else 0])
        print(f"after ep{ep} seed={sd} success@{succ} frames={len(frames)} events={[e for _, e in events]}", flush=True)
    np.savez(os.path.join(WORK, "traj_chain_carry.npz"), **out)
    env.close()
    print("CARRY-RECORD-DONE", flush=True)
