"""Generate demonstration episodes for the STRICT stack task via the hybrid expert:
trained lenient policy transports+positions, scripted oracle descends/releases/retreats.

Measured 2026-11-29 (smoke_hybrid.py): 5/8 strict success, successes are genuine
stable placements (xy 2-18mm, zdiff exact, up=1.00, vel~0, no pad contact).

Only successful episodes are recorded, in the exact npz format train_sac_her.py's
prefill_demos() expects.

Usage: python make_stack_demos.py [--episodes 160] [--out demos_stack_strict.npz]
"""
import argparse
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SCENE_DEFAULT = os.path.join(HERE, "render_local", "scene.xml")
CKPT_LENIENT = os.path.join(HERE, "artifacts_render", "ckpt_stack.zip")


class HybridPlacer:
    """lenient-policy transport -> scripted descend -> release -> retreat."""

    def __init__(self, env, model):
        self.env = env
        self.model = model

    def reset(self):
        self.phase = "policy"
        self.release_ticks = 0

    def _cube(self, which):
        adr = self.env.cube_a_qpos if which == "a" else self.env.cube_b_qpos
        return self.env.data.qpos[adr:adr + 3].copy()

    def act(self, obs):
        env = self.env
        if self.phase == "policy":
            batched = {k: np.asarray(v)[None] for k, v in obs.items()}
            act, _ = self.model.predict(batched, deterministic=True)
            act = np.asarray(act[0], dtype=np.float64)
            ca, cb = self._cube("a"), self._cube("b")
            xy = np.linalg.norm(ca[:2] - cb[:2])
            zdiff = ca[2] - cb[2]
            if xy < 0.015 and 0.055 < zdiff < 0.085:
                self.phase = "descend"
            return act
        if self.phase == "descend":
            ca, cb = self._cube("a"), self._cube("b")
            target = cb + np.array([0, 0, env.cube_size + 0.0015])
            delta = target - ca
            act_xy = np.clip(delta[:2] / env.pos_action_scale, -0.5, 0.5)
            act_z = float(np.clip(delta[2] / env.pos_action_scale, -0.06, 0.06))
            if abs(delta[2]) < 0.002:
                self.phase = "release"
            return np.array([act_xy[0], act_xy[1], act_z, -1.0])
        if self.phase == "release":
            self.release_ticks += 1
            if self.release_ticks > 8:
                self.phase = "retreat"
            return np.array([0.0, 0.0, 0.0, 1.0])
        return np.array([0.0, 0.0, 0.3, 1.0])  # retreat


class ScriptedPlacerReal:
    """Pure scripted oracle for real_lime (-12cm floor + chassis/lidar avoidance):
    lift/travel above B -> align xy -> gentle descend -> open gripper -> retreat up."""

    def __init__(self, env, release_ticks_max=8):
        self.env = env
        self.release_ticks_max = release_ticks_max

    def reset(self):
        self.phase = "travel"
        self.release_ticks = 0

    def _cube(self, which):
        adr = self.env.cube_a_qpos if which == "a" else self.env.cube_b_qpos
        return self.env.data.qpos[adr:adr + 3].copy()

    def act(self, obs):
        env = self.env
        ca, cb = self._cube("a"), self._cube("b")
        if self.phase == "travel":
            # Move cube A directly above cube B at safe clearance (cb.z + 9cm ~ +0.0m, clears B and chassis)
            tgt = cb + np.array([0.0, 0.0, env.cube_size + 0.045])
            delta = tgt - ca
            act_xyz = np.clip(delta / env.pos_action_scale, -0.45, 0.45)
            if np.linalg.norm(ca[:2] - cb[:2]) < 0.012 and abs(delta[2]) < 0.015:
                self.phase = "descend"
            return np.array([act_xyz[0], act_xyz[1], act_xyz[2], -1.0])
        if self.phase == "descend":
            target = cb + np.array([0.0, 0.0, env.cube_size + 0.0015])
            delta = target - ca
            act_xy = np.clip(delta[:2] / env.pos_action_scale, -0.4, 0.4)
            act_z = float(np.clip(delta[2] / env.pos_action_scale, -0.08, 0.08))
            if abs(delta[2]) < 0.003 and np.linalg.norm(delta[:2]) < 0.012:
                self.phase = "release"
            return np.array([act_xy[0], act_xy[1], act_z, -1.0])
        if self.phase == "release":
            self.release_ticks += 1
            if self.release_ticks > self.release_ticks_max:
                self.phase = "retreat"
            return np.array([0.0, 0.0, 0.0, 1.0])
        return np.array([0.0, 0.0, 0.35, 1.0])


def generate(env, model, episodes, out_path, seed0=50000, verbose=True, scripted_real=False, release_ticks_max=8):
    successes = []
    collisions = 0
    rec = {k: [] for k in ['obs_observation', 'obs_achieved_goal', 'obs_desired_goal',
                           'nobs_observation', 'nobs_achieved_goal', 'nobs_desired_goal',
                           'actions', 'rewards', 'dones']}
    total_steps = 0
    pol = ScriptedPlacerReal(env, release_ticks_max=release_ticks_max) if scripted_real else HybridPlacer(env, model)
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        pol.reset()
        ep_transitions = []
        ep_col = False
        done = False
        info = {}
        while not done:
            act = pol.act(obs)
            nobs, rew, term, trunc, info = env.step(act)
            if info.get('body_collision', False):
                ep_col = True
            ep_transitions.append((obs, nobs, act, rew, term))
            obs = nobs
            done = term or trunc
        if ep_col:
            collisions += 1
        succ = bool(info.get('is_success', False)) and not ep_col
        successes.append(succ)
        if succ:
            for (o, no, a, r, t) in ep_transitions:
                rec['obs_observation'].append(o['observation'])
                rec['obs_achieved_goal'].append(o['achieved_goal'])
                rec['obs_desired_goal'].append(o['desired_goal'])
                rec['nobs_observation'].append(no['observation'])
                rec['nobs_achieved_goal'].append(no['achieved_goal'])
                rec['nobs_desired_goal'].append(no['desired_goal'])
                rec['actions'].append(a)
                rec['rewards'].append(r)
                rec['dones'].append(t)
            total_steps += len(ep_transitions)
        if verbose and (ep + 1) % 10 == 0:
            print('[demo] ep %d/%d clean_success %d/%d collisions %d' % (
                ep + 1, episodes, sum(successes), ep + 1, collisions), flush=True)

    print('[demo] strict clean success rate: %.2f (%d/%d), collisions: %d, recorded transitions: %d' % (
        np.mean(successes) if successes else 0.0, sum(successes), len(successes), collisions, total_steps))
    if total_steps > 0:
        out = {
            'obs_observation': np.array(rec['obs_observation']),
            'obs_achieved_goal': np.array(rec['obs_achieved_goal']),
            'obs_desired_goal': np.array(rec['obs_desired_goal']),
            'next_obs_observation': np.array(rec['nobs_observation']),
            'next_obs_achieved_goal': np.array(rec['nobs_achieved_goal']),
            'next_obs_desired_goal': np.array(rec['nobs_desired_goal']),
            'actions': np.array(rec['actions']),
            'rewards': np.array(rec['rewards']),
            'dones': np.array(rec['dones']),
            'obs_keys': np.array(['observation', 'achieved_goal', 'desired_goal']),
            'episode_success': np.array(successes),
        }
        np.savez(out_path, **out)
        print('[demo] saved to', out_path, flush=True)
    return np.mean(successes) if successes else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, default=160)
    p.add_argument('--out', type=str, default=os.path.join(HERE, 'demos_stack_strict.npz'))
    p.add_argument('--scene', type=str, default=SCENE_DEFAULT)
    p.add_argument('--real-lime', action='store_true')
    p.add_argument('--grip-sec', type=float, default=0.0)
    args = p.parse_args()

    from env_lime_stack_strict import LimeStackStrictEnv
    if args.real_lime:
        sc = os.path.join(HERE, "render_local", "scene_lime_real.xml") if os.name == "nt" else "/content/work/scene_lime_real.xml"
        if args.scene != SCENE_DEFAULT:
            sc = args.scene
        kw = dict(spawn_mode="real_lime", random_yaw=True, diverse_init=True, table_z=-0.12, collision_penalty=1.0)
        rticks = 8
        if args.grip_sec > 0.0:
            kw.update(max_steps=140, grip_open_sec=args.grip_sec, grip_close_sec=args.grip_sec,
                      grip_toggle_penalty=0.4, action_penalty=0.08)
            rticks = max(8, int(round(args.grip_sec * 20)) + 2)
        env = LimeStackStrictEnv(sc, **kw)
        generate(env, None, args.episodes, args.out, scripted_real=True, release_ticks_max=rticks)
        print('DEMOGEN-DONE', flush=True)
        return

    import torch
    torch.set_num_threads(2)
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv

    venv = DummyVecEnv([lambda: LimeStackStrictEnv(args.scene)])
    model = SAC.load(CKPT_LENIENT, env=venv)
    env = LimeStackStrictEnv(args.scene)
    generate(env, model, args.episodes, args.out)
    print('DEMOGEN-DONE', flush=True)


if __name__ == '__main__':
    main()
