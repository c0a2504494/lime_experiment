"""Hybrid placement test: trained lenient policy transports+positions the cube
(what it provably does well), then a scripted oracle takes over for
descend -> release -> retreat. Measures strict success rate.

This is the candidate DEMO GENERATOR for strict-placement fine-tuning.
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

# load lenient policy with matching env class (needs vec env for spaces)
venv = DummyVecEnv([lambda: LimeStackStrictEnv(SCENE)])
model = SAC.load(os.path.join(HERE, "artifacts_render", "ckpt_stack.zip"), env=venv)


def cube_pos(env, which):
    adr = env.cube_a_qpos if which == "a" else env.cube_b_qpos
    return env.data.qpos[adr:adr + 3].copy()


def run_episode(env, seed, verbose=False):
    obs, _ = env.reset(seed=seed)
    # phase 1: lenient policy until positional alignment while holding (its specialty)
    # NOTE: obs from the strict env has identical layout; HER goal set by reset.
    phase = "policy"
    release_ticks = 0
    strict_at = None
    handoff_step = None
    for step in range(env.max_steps):
        st = env.strict_status()
        if st["all_ok"]:
            strict_at = step
            break
        if phase == "policy":
            batched = {k: np.asarray(v)[None] for k, v in obs.items()}
            act, _ = model.predict(batched, deterministic=True)
            act = np.asarray(act[0], dtype=np.float64)
            # handoff when positionally aligned (xy good, held, small residual height)
            ca, cb = cube_pos(env, "a"), cube_pos(env, "b")
            xy = np.linalg.norm(ca[:2] - cb[:2])
            zdiff = ca[2] - cb[2]
            if xy < 0.015 and 0.055 < zdiff < 0.085 and step > 3:
                phase = "descend"
                handoff_step = step
                if verbose:
                    print(f"  handoff at step {step}: xy={xy*1000:.0f}mm zdiff={zdiff*1000:.0f}mm")
        elif phase == "descend":
            ca, cb = cube_pos(env, "a"), cube_pos(env, "b")
            target = cb + np.array([0, 0, env.cube_size + 0.0015])
            delta = target - ca
            act_xy = np.clip(delta[:2] / env.pos_action_scale, -0.5, 0.5)
            act_z = float(np.clip(delta[2] / env.pos_action_scale, -0.06, 0.06))
            act = np.array([act_xy[0], act_xy[1], act_z, -1.0])
            if abs(delta[2]) < 0.002:
                phase = "release"
        elif phase == "release":
            release_ticks += 1
            act = np.array([0.0, 0.0, 0.0, 1.0])
            if release_ticks > 8:
                phase = "retreat"
        else:  # retreat
            act = np.array([0.0, 0.0, 0.3, 1.0])

        obs, r, term, trunc, info = env.step(act)
        if term:
            strict_at = step
            break
    final = env.strict_status()
    return dict(strict_at=strict_at, final=final, handoff=handoff_step, endphase=phase)


N = 8
oks = 0
for ep in range(N):
    env = LimeStackStrictEnv(SCENE)
    res = run_episode(env, 40000 + ep, verbose=True)
    f = res["final"]
    ok = res["strict_at"] is not None
    oks += ok
    print(f"ep{ep}: strict={'YES@'+str(res['strict_at']) if ok else 'no'} handoff={res['handoff']} endphase={res['endphase']} "
          f"| final pos={f['pos_ok']} open={f['grip_open']} nocontact={f['no_contact']} "
          f"vel={f['vel_ok']}({f['linvel']:.3f}) up={f['up_ok']}({f['up']:.2f}) "
          f"xy={f['xy']*1000:.0f}mm zd={f['zdiff']*1000:.0f}mm", flush=True)

print(f"\nHYBRID STRICT-SUCCESS {oks}/{N}")
print("SMOKE-DONE")
