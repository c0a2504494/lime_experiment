"""Rollout recorder (torch+mujoco physics, NO rendering) — run in venv-render.
Records qpos trajectory per policy step for both tasks into render_local/traj_*.npz.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "render_local")
sys.path.insert(0, HERE)

SCENE = os.path.join(WORK, "scene.xml")


def rollout(task, ckpt, n_episodes=3):
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv
    if task == "grasp":
        from env_lime_grasp import LimeGraspEnv as EnvCls
    else:
        from env_lime_stack import LimeStackEnv as EnvCls

    env = DummyVecEnv([lambda: EnvCls(SCENE)])
    model = SAC.load(ckpt, env=env)
    # use the inner real env for data access
    real = env.envs[0]

    out = {}
    for ep in range(n_episodes):
        obs = env.reset()  # vec obs dict batched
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
        print(task, f"ep{ep}", "success" if succ else "FAIL", len(frames), "steps", flush=True)
    np.savez(os.path.join(WORK, f"traj_{task}.npz"), **out)


rollout("grasp", os.path.join(HERE, "artifacts_render", "ckpt_grasp.zip"))
rollout("stack", os.path.join(HERE, "artifacts_render", "ckpt_stack.zip"))
print("ALL-ROLLOUTS-DONE", flush=True)
