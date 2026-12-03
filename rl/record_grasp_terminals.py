"""Record true terminal states of the 1.0s grasp policy (ckpt_curr1s_grasp_120k.zip)
for distribution-matched stack training (zero handoff gap, no CARRY flip needed).
"""
import os, sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "render_local")
sys.path.insert(0, HERE)
SCENE = os.path.join(WORK, "scene_lime_real.xml")
TABLE_Z = -0.12

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from env_lime_grasp import LimeGraspEnv


def main():
    n_episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 260
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "grasp_terminals_real1s.npz")
    ck = os.path.join(HERE, "artifacts_render", "ckpt_curr1s_grasp_120k.zip")

    kw = dict(
        spawn_mode="real_lime", random_yaw=True, table_z=TABLE_Z, collision_penalty=1.0,
        max_steps=100, grip_open_sec=1.0, grip_close_sec=1.0,
        grip_toggle_penalty=0.15, action_penalty=0.01,
    )
    vec = DummyVecEnv([lambda: LimeGraspEnv(SCENE, **kw)])
    model = SAC.load(ck, env=vec)
    env = LimeGraspEnv(SCENE, **kw)

    qpos_list, qvel_list, ctrl_list = [], [], []
    ca = env.cube_a_qpos

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=40_000 + ep)
        captured = False
        for step in range(100):
            b = {k: np.asarray(v)[None] for k, v in obs.items()}
            # Mostly deterministic + slight noise on every 4th ep for richer terminal spread
            act, _ = model.predict(b, deterministic=(ep % 4 != 3))
            obs, rew, term, trunc, info = env.step(act[0])
            az = env.data.qpos[ca + 2]
            grip = float(np.atleast_1d(env.data.qpos[env.grip_qpos_adr])[0])
            # Exact same handoff trigger used in chain (az > table+6.5cm, grip closed, no body/table collision)
            if az > (TABLE_Z + 0.065) and grip < 0.005 and not info.get("body_collision", False):
                # Hold gripper firmly closed for 3 ticks so friction seats before handing to stack
                for _ in range(3):
                    env.data.ctrl[env.grip_act_idx] = -0.010
                    for _ in range(env.frame_skip):
                        mujoco.mj_step(env.model, env.data)
                if env.data.qpos[ca + 2] > (TABLE_Z + 0.055) and not env._has_body_collision():
                    qpos_list.append(env.data.qpos.copy())
                    qvel_list.append(env.data.qvel.copy())
                    ctrl_list.append(env.data.ctrl.copy())
                    captured = True
                break
            if term or trunc:
                break
        if (ep + 1) % 40 == 0:
            print(f"[term-rec] ep {ep+1}/{n_episodes} captured={len(qpos_list)}", flush=True)

    np.savez(
        out_path,
        qpos=np.array(qpos_list),
        qvel=np.array(qvel_list),
        ctrl=np.array(ctrl_list),
    )
    print(f"[term-rec] DONE saved {len(qpos_list)}/{n_episodes} true grasp terminal states -> {out_path}", flush=True)
    env.close(); vec.close()


if __name__ == "__main__":
    main()
