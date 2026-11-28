"""Trained SAC policy inference for deployment (sim or real robot).

Loads the trained checkpoint zip and exposes a minimal predict() interface.
The network is tiny (MLP) so CPU inference is a few hundred microseconds —
easily fast enough for the 20Hz control loop.

Requirements: torch + stable_baselines3 (+ gymnasium). On the robot PC these
install into a venv in minutes; no GPU needed.

Usage:
    runner = PolicyRunner("ckpt_grasp.zip", task="grasp")
    action = runner.predict(obs_dict)  # obs_dict keys: observation/achieved_goal/desired_goal
    # action = np.array shape (4,): [dx, dy, dz, grip] in [-1, 1]

IMPORTANT — goal injection:
    HER policies are goal-conditioned: the observation dict MUST contain the
    desired_goal used at training time. For grasp: spawn_pos + 8cm z. For stack:
    cubeB_pos + 57mm z. These must be computed per episode, exactly like the env does.
"""
import numpy as np


class PolicyRunner:
    def __init__(self, ckpt_path, task="grasp"):
        from stable_baselines3 import SAC
        from stable_baselines3.common.vec_env import DummyVecEnv
        # SAC.load with HER replay buffer requires an env object for space
        # construction. We build a minimal dummy env via the training env classes
        # when available; otherwise pass env=None and rely on stored spaces.
        self.task = task
        try:
            import sys
            sys.path.insert(0, "..")  # rl/ dir with env_lime_*.py
            from env_lime_grasp import LimeGraspEnv
            from env_lime_stack import LimeStackEnv
            envcls = {"grasp": LimeGraspEnv, "stack": LimeStackEnv}[task]
            env = DummyVecEnv([lambda: envcls(self._scene_path())])
            self.model = SAC.load(ckpt_path, env=env)
        except Exception as e:
            # fallback: pure weight load without env (works if spaces stored)
            self.model = SAC.load(ckpt_path)
            print("[policy] env-less load fallback:", e)

    @staticmethod
    def _scene_path():
        import os
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(here, "scene.xml")

    def predict(self, obs_dict):
        """obs_dict -> action np.array (4,) in [-1,1]. Deterministic (no exploration)."""
        # SB3 expects batch dim for dict obs
        batched = {k: np.asarray(v)[None] for k, v in obs_dict.items()}
        act, _ = self.model.predict(batched, deterministic=True)
        return np.asarray(act[0], dtype=np.float64)


def make_goal(task, cube_a_pos, cube_b_pos=None):
    """Compute the desired_goal exactly as the training env does.
    grasp: cube A spawn pos + 8cm z.  stack: cube B pos + 57mm z."""
    if task == "grasp":
        return np.asarray(cube_a_pos, dtype=np.float64) + np.array([0, 0, 0.08])
    if task == "stack":
        assert cube_b_pos is not None
        return np.asarray(cube_b_pos, dtype=np.float64) + np.array([0, 0, 0.057])
    raise ValueError(task)
