"""Smoke test: can strict success be achieved AT ALL in the strict env?
A scripted placement controller (ground-truth positions, EE-delta actions)
attempts transport -> descend -> release -> retreat. Reports per-criterion
pass/fail over time and the strict success rate.

This script doubles as the PROTOTYPE for the demo generator.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "render_local")
sys.path.insert(0, HERE)
SCENE = os.path.join(WORK, "scene.xml")

from env_lime_stack_strict import LimeStackStrictEnv
import mujoco


def cube_pos(env, which):
    adr = env.cube_a_qpos if which == "a" else env.cube_b_qpos
    return env.data.qpos[adr:adr + 3].copy()


def scripted_step(env, phase_state):
    """Returns action (4,). Uses ground truth cube positions — demo oracle."""
    ca = cube_pos(env, "a")
    cb = cube_pos(env, "b")
    half = env.cube_size  # center-to-center when stacked

    target_above = cb + np.array([0, 0, half + 0.030])   # 30mm above resting position
    target_place = cb + np.array([0, 0, half + 0.0015])  # 1.5mm gap at release

    if phase_state["phase"] == "transport":
        delta = target_above - ca
        delta[2] = max(delta[2], 0.0)  # don't descend yet
        if np.linalg.norm(delta[:2]) < 0.004:
            phase_state["phase"] = "descend"
        act = np.clip(delta / env.pos_action_scale, -1, 1)
        return np.array([act[0], act[1], act[2], -1.0])  # keep closed

    if phase_state["phase"] == "descend":
        delta = target_place - ca
        # xy fine centering + slow descent (max ~2.5mm/step)
        act_xy = np.clip(delta[:2] / env.pos_action_scale, -1, 1)
        act_z = np.clip(delta[2] / env.pos_action_scale, -0.05, 0.05)
        if abs(delta[2]) < 0.002:
            phase_state["phase"] = "release"
            phase_state["release_ticks"] = 0
        return np.array([act_xy[0], act_xy[1], act_z, -1.0])

    if phase_state["phase"] == "release":
        phase_state["release_ticks"] += 1
        if phase_state["release_ticks"] > 8:  # hold still, open, wait ~0.4s
            phase_state["phase"] = "retreat"
        return np.array([0.0, 0.0, 0.0, 1.0])  # open

    # retreat: rise slowly, stay open
    phase_state["retreat_ticks"] = phase_state.get("retreat_ticks", 0) + 1
    return np.array([0.0, 0.0, 0.3, 1.0])


N = 6
stats = []
for ep in range(N):
    env = LimeStackStrictEnv(SCENE)
    obs, _ = env.reset(seed=30000 + ep)
    ps = {"phase": "transport"}
    strict_at = None
    fail_counts = {"pos_ok": 0, "grip_open": 0, "no_contact": 0, "vel_ok": 0, "up_ok": 0}
    post_release_checks = []
    for step in range(env.max_steps):
        act = scripted_step(env, ps)
        obs, r, term, trunc, info = env.step(act)
        st = env.strict_status()
        if ps["phase"] in ("release", "retreat"):
            post_release_checks.append(st)
            for k in fail_counts:
                if not st[k]:
                    fail_counts[k] += 1
        if term:
            strict_at = step
            break
    final = env.strict_status()
    stats.append((ep, strict_at, final, ps["phase"]))
    print(f"ep{ep}: strict_success_at={strict_at} endphase={ps['phase']} "
          f"final: pos={final['pos_ok']} open={final['grip_open']} nocontact={final['no_contact']} "
          f"vel={final['vel_ok']}({final['linvel']:.3f}) up={final['up_ok']}({final['up']:.2f}) "
          f"xy={final['xy']*1000:.0f}mm zdiff={final['zdiff']*1000:.0f}mm", flush=True)
    if post_release_checks:
        fc = {k: v for k, v in fail_counts.items() if v}
        print(f"   post-release fail counts (of {len(post_release_checks)} checks): {fc}", flush=True)

n = sum(1 for _, s, _, _ in stats if s is not None)
print(f"\nSTRICT-SUCCESS {n}/{N}")
print("SMOKE-DONE")
