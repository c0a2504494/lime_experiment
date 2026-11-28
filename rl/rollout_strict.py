"""Strict-stack rollout recorder (torch process, no rendering)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "render_local")
sys.path.insert(0, HERE)
SCENE = os.path.join(WORK, "scene.xml")

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from env_lime_stack_strict import LimeStackStrictEnv

env = DummyVecEnv([lambda: LimeStackStrictEnv(SCENE)])
model = SAC.load(os.path.join(HERE, "artifacts_render", "ckpt_strict.zip"), env=env)
real = env.envs[0]

out = {}
for ep in range(3):
    obs = env.reset()
    frames = []
    succ = False
    for step in range(real.max_steps + 1):
        act, _ = model.predict(obs, deterministic=True)
        obs, r, done, info = env.step(act)
        frames.append(real.data.qpos.copy())
        if done[0]:
            succ = bool(info[0].get("is_success", False))
            break
    out[f"ep{ep}"] = np.array(frames)
    out[f"ep{ep}_success"] = np.array([1 if succ else 0])
    print("strict", f"ep{ep}", "success" if succ else "FAIL", len(frames), "steps", flush=True)
np.savez(os.path.join(WORK, "traj_strict.npz"), **out)
print("STRICT-ROLLOUT-DONE", flush=True)
