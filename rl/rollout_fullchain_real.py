"""Real TurtleBot3 Lime (-12cm floor + chassis/LiDAR avoidance + both-cube random yaw)
full evaluation: single grasp, single stack, and full chain with synchronized CARRY handoff & retry.
"""
import os, sys
import numpy as np
import mujoco as _mj

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "render_local")
sys.path.insert(0, HERE)
SCENE = os.path.join(WORK, "scene_lime_real.xml")

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from env_lime_grasp import LimeGraspEnv
from env_lime_stack_strict import LimeStackStrictEnv
from env_lime_stack import CARRY_POSE

TABLE_Z = -0.12
SETTLE_STEPS = 4
INTERP_STEPS = 16


def eval_single_grasp(ckpt_path, n=12):
    venv = DummyVecEnv([lambda: LimeGraspEnv(SCENE, spawn_mode="real_lime", random_yaw=True, table_z=TABLE_Z, collision_penalty=1.0)])
    model = SAC.load(ckpt_path, env=venv)
    real = venv.envs[0]
    succs, clean, cols = 0, 0, 0
    for ep in range(n):
        obs = venv.reset()
        ep_col, ok = False, False
        for _ in range(real.max_steps + 1):
            act, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = venv.step(act)
            if info[0].get("body_collision", False):
                ep_col = True
            if done[0]:
                ok = bool(info[0].get("is_success", False))
                break
        if ok:
            succs += 1
            if not ep_col:
                clean += 1
        if ep_col:
            cols += 1
    venv.close()
    return succs, clean, cols


def eval_single_stack(ckpt_path, n=12):
    venv = DummyVecEnv([lambda: LimeStackStrictEnv(SCENE, spawn_mode="real_lime", random_yaw=True, diverse_init=True, table_z=TABLE_Z, collision_penalty=1.0)])
    model = SAC.load(ckpt_path, env=venv)
    real = venv.envs[0]
    succs, clean, cols = 0, 0, 0
    for ep in range(n):
        obs = venv.reset()
        ep_col, ok = False, False
        for _ in range(real.max_steps + 1):
            act, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = venv.step(act)
            if info[0].get("body_collision", False):
                ep_col = True
            if done[0]:
                ok = bool(info[0].get("is_success", False))
                break
        if ok:
            succs += 1
            if not ep_col:
                clean += 1
        if ep_col:
            cols += 1
    venv.close()
    return succs, clean, cols


def run_real_chain(env, grasp, stack, seed, max_steps=600):
    np.random.seed(seed * 1000 + 7)
    obs, _ = env.reset(seed=seed)
    ca, cb = env.cube_a_qpos, env.cube_b_qpos

    # Place cube A back on the -12cm floor in real_lime safe envelope with random 0-360 yaw
    rng = np.random.RandomState(seed * 7 + 1)
    bpos0 = env.data.qpos[cb:cb + 3].copy()
    half = env.cube_size / 2.0
    ax, ay = 0.20, -0.06
    for _ in range(200):
        r = rng.uniform(0.165, 0.240)
        th = rng.uniform(-np.pi / 4.0, np.pi / 4.0)
        px, py = r * np.cos(th), r * np.sin(th)
        dx = max(0.0, px - 0.104, -0.162 - px)
        dy = max(0.0, abs(py) - 0.133)
        if np.hypot(dx, dy) > 0.048 and 0.075 < np.hypot(px - bpos0[0], py - bpos0[1]) < 0.14:
            ax, ay = px, py
            break
    ya = rng.uniform(0.0, 2.0 * np.pi)
    aq = [np.cos(ya / 2.0), 0.0, 0.0, np.sin(ya / 2.0)]
    env.data.qpos[ca:ca + 7] = [ax, ay, TABLE_Z + half + 0.0002] + aq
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
    col_steps = 0

    for step in range(max_steps):
        az = env.data.qpos[ca + 2]
        bz = env.data.qpos[cb + 2]
        bpos = env.data.qpos[cb:cb + 3]
        apos = env.data.qpos[ca:ca + 3]
        xy = np.hypot(apos[0] - bpos[0], apos[1] - bpos[1])
        zdiff = az - bz
        grip = float(np.atleast_1d(env.data.qpos[env.grip_qpos_adr])[0])
        on_table = az < (TABLE_Z + 0.035)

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
            if az > (TABLE_Z + 0.065) and grip < 0.005:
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
            info = {"body_collision": env._has_body_collision()}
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
            info = {"body_collision": env._has_body_collision()}
        else:
            obs = env.make_obs()
            pol = grasp if mode == "GRASP" else stack
            act, _ = pol.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)

        if info.get("body_collision", False):
            col_steps += 1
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
    return np.array(frames), np.array(modes), events, success_step, col_steps


if __name__ == "__main__":
    ck_g = os.path.join(HERE, "artifacts_render", "ckpt_grasp_real_500k.zip")
    ck_s2 = os.path.join(HERE, "artifacts_render", "ckpt_stack_real_s2_250k.zip")
    ck_s3 = os.path.join(HERE, "artifacts_render", "ckpt_stack_real_s3_75k.zip")

    gs, gc, gcol = eval_single_grasp(ck_g, 12)
    print(f"[SINGLE GRASP_REAL 500k] succ={gs}/12 clean={gc}/12 col_eps={gcol}/12", flush=True)

    s2s, s2c, s2col = eval_single_stack(ck_s2, 12)
    print(f"[SINGLE STACK_REAL S2-250k] succ={s2s}/12 clean={s2c}/12 col_eps={s2col}/12", flush=True)

    s3s, s3c, s3col = eval_single_stack(ck_s3, 12)
    print(f"[SINGLE STACK_REAL S3-325k] succ={s3s}/12 clean={s3c}/12 col_eps={s3col}/12", flush=True)

    best_stack = ck_s2 if s2s >= s3s else ck_s3
    print(f"[FULL CHAIN] using stack={os.path.basename(best_stack)}", flush=True)

    vec = DummyVecEnv([lambda: LimeStackStrictEnv(SCENE, spawn_mode="real_lime", random_yaw=True, diverse_init=True, table_z=TABLE_Z, collision_penalty=1.0)])
    grasp = SAC.load(ck_g, env=vec)
    stack = SAC.load(best_stack, env=vec)
    env = LimeStackStrictEnv(SCENE, spawn_mode="real_lime", random_yaw=True, diverse_init=True, table_z=TABLE_Z, collision_penalty=1.0)

    results = []
    wins, first_try, col_eps = 0, 0, 0
    for sd in range(16):
        frames, modes, events, succ, csteps = run_real_chain(env, grasp, stack, sd)
        nret = sum(1 for _, e in events if "RETURN" in e)
        if succ is not None:
            wins += 1
            if nret == 0:
                first_try += 1
        if csteps > 0:
            col_eps += 1
        results.append((sd, frames, events, succ, nret, csteps))
        print(f"real_chain seed={sd:2d} succ={str(succ):>4s} ret={nret:2d} col_st={csteps:2d} evs={[e for _, e in events[:8]]}", flush=True)
    print(f"REAL-CHAIN-SCORE: total={wins}/16 first={first_try}/16 col_eps={col_eps}/16", flush=True)

    # Save top 3 episodes (prefer 1 first-try + 1 retry win + 1 more win or fail)
    firsts = [r for r in results if r[3] is not None and r[4] == 0]
    retries = [r for r in results if r[3] is not None and r[4] > 0]
    fails = [r for r in results if r[3] is None]
    picks = firsts[:2] + retries[:1]
    if len(picks) < 3:
        for pool in (retries[1:], firsts[2:], fails):
            for r in pool:
                if len(picks) < 3 and r not in picks:
                    picks.append(r)

    out = {}
    for idx, (sd, frames, events, succ, nret, csteps) in enumerate(picks[:3]):
        out[f"ep{idx}"] = frames[:300] if succ is None else frames
        out[f"ep{idx}_meta"] = np.array([sd, succ if succ is not None else -1, nret, csteps])
        print(f"PICKED ep{idx} seed={sd} succ={succ} ret={nret} col_st={csteps} frames={len(out[f'ep{idx}'])}", flush=True)
    np.savez(os.path.join(WORK, "traj_real_chain.npz"), **out)
    env.close()
    print("REAL-EVAL-DONE", flush=True)
