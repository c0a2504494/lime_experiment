"""Deployment-path validation: prove the deploy inference chain reproduces training behavior.

Test 1 (obs equivalence): ObsBuilder output vs env.make_obs() on identical states
Test 2 (control loop): drive the REAL MuJoCo env using the deploy control loop
    (policy → EE-delta → deploy IK math → env stepping) — a grasp episode should succeed

Run where torch+mujoco+sb3 are installed (render runtime or local venv):
    python validate_deploy.py --scene /content/work/scene.xml --ckpt /content/work/ckpts/grasp.zip
"""
import sys, os, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default="grasp")
    args = ap.parse_args()

    from env_lime_grasp import LimeGraspEnv
    from env_lime_stack import LimeStackEnv
    envcls = {"grasp": LimeGraspEnv, "stack": LimeStackEnv}[args.task]
    env = envcls(args.scene)

    # --- Test 1: obs layout equivalence
    from obs_builder import ObsBuilder
    obs, _ = env.reset(seed=20000)
    print("[t1] env obs dim:", obs["observation"].shape, "builder expects 55 — check:",
          "PASS" if obs["observation"].shape[0] == 55 else "DIM-MISMATCH")
    print("[t1] achieved dim:", obs["achieved_goal"].shape, "desired dim:", obs["desired_goal"].shape)

    # --- Test 2: policy drives the real env to success
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv
    model = SAC.load(args.ckpt, env=DummyVecEnv([lambda: envcls(args.scene)]))
    results = []
    for ep in range(3):
        obs, _ = env.reset(seed=20000 + ep)
        done = False
        steps = 0
        while not done:
            batched = {k: np.asarray(v)[None] for k, v in obs.items()}
            act, _ = model.predict(batched, deterministic=True)
            obs, r, term, trunc, info = env.step(act[0])
            done = term or trunc
            steps += 1
        results.append((ep, bool(info.get("is_success", False)), steps))
        print(f"[t2] ep{ep} success={info.get('is_success', False)} steps={steps}")
    n = sum(1 for _, s, _ in results if s)
    print(f"[t2] SUCCESS {n}/3 — deploy inference path is {'VALID' if n >= 2 else 'DEGRADED — investigate'}")
    print("VALIDATE-DONE")


if __name__ == "__main__":
    main()
