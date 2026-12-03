"""Progressive gripper-speed curriculum (0.3s -> 0.8s -> 1.4s -> 2.0s) with Auto-DAgger demo refresh.

Solves the HER sparse-exploration bottleneck for slow real-world grippers (2.0s = 40 steps @ 20Hz):
  1. Warm-start each stage from the previous faster-gripper checkpoint (starting from fg650k / s2_250k).
  2. Refresh SAC entropy coefficient (min ent_coef=0.03) so policy stays plastic for new timing.
  3. Auto-DAgger: use current policy for approach + scripted hold for the new grip_sec to generate
     fresh 1-toggle clean demos right into the replay buffer before each stage begins.
  4. Light penalties during intermediate stages (avoid freeze trap), full penalties at final 2.0s stage.
  5. Sync checkpoints + `curriculum_status.json` to ARTIFACT_GIST every eval.
"""
import argparse
import base64
import json
import math
import os
import sys
import time
import urllib.request
import numpy as np
import torch
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Colab broken cv2 workaround
try:
    import cv2
    if not hasattr(cv2, "ocl"):
        class _Ocl:
            @staticmethod
            def setUseOpenCL(_): pass
        cv2.ocl = _Ocl
except Exception:
    pass

from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from env_lime_grasp import LimeGraspEnv
from env_lime_stack_strict import LimeStackStrictEnv
from make_stack_demos import ScriptedPlacerReal


def _make_env(task, scene, grip_sec, is_final=False, terminal_bank=""):
    tog_pen = 0.15 if is_final else 0.05
    act_pen = 0.01 if is_final else 0.003
    if task == "grasp":
        msteps = max(85, int(round(75 + grip_sec * 25)))
        return LimeGraspEnv(
            scene, spawn_mode="real_lime", random_yaw=True, table_z=-0.12, collision_penalty=1.0,
            max_steps=msteps, grip_open_sec=grip_sec, grip_close_sec=grip_sec,
            grip_toggle_penalty=tog_pen, action_penalty=act_pen,
        )
    elif task == "stack":
        msteps = max(105, int(round(95 + grip_sec * 25)))
        return LimeStackStrictEnv(
            scene, spawn_mode="real_lime", random_yaw=True, diverse_init=True, table_z=-0.12, collision_penalty=1.0,
            max_steps=msteps, grip_open_sec=grip_sec, grip_close_sec=grip_sec,
            grip_toggle_penalty=tog_pen, action_penalty=act_pen, terminal_bank=terminal_bank,
        )
    raise ValueError(f"unknown task: {task}")


def _gist_patch(gist_id, files_dict, tok_path="/content/work/.ghtok"):
    if not gist_id or not os.path.exists(tok_path):
        return
    try:
        tok = open(tok_path, encoding="utf-8").read().strip()
        body = json.dumps({"files": files_dict}).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.github.com/gists/{gist_id}", data=body, method="PATCH",
            headers={"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json",
                     "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            r.read()
    except Exception as e:
        print(f"[sync] patch warning: {e}", flush=True)


def _fetch_seed_ckpt(gist_id, dest_path, tok_path="/content/work/.ghtok"):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 100_000:
        return dest_path
    if not gist_id or not os.path.exists(tok_path):
        return None
    try:
        tok = open(tok_path, encoding="utf-8").read().strip()
        req = urllib.request.Request(
            f"https://api.github.com/gists/{gist_id}",
            headers={"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=90) as r:
            g = json.load(r)
        f = g["files"].get("ckpt_latest_zip.b64")
        if not f:
            return None
        if f.get("truncated"):
            with urllib.request.urlopen(urllib.request.Request(f["raw_url"], headers={"Authorization": "Bearer " + tok}), timeout=300) as r2:
                content = r2.read().decode("utf-8")
        else:
            content = f["content"]
        raw = base64.b64decode(content)
        with open(dest_path, "wb") as out:
            out.write(raw)
        print(f"[seed] fetched {len(raw)} bytes from gist {gist_id}", flush=True)
        return dest_path
    except Exception as e:
        print(f"[seed] fetch failed: {e}", flush=True)
        return None


def _auto_dagger_prefill(model, task, scene, grip_sec, is_final, n_episodes=100, seed0=20000, terminal_bank=""):
    """Generate clean 1-toggle demos for the NEW grip_sec using the current policy (grasp) or oracle (stack)
    and inject them directly into model.replay_buffer."""
    env = _make_env(task, scene, grip_sec, is_final=is_final, terminal_bank=terminal_bank)
    hold_steps = max(8, int(round(grip_sec * 20)) + 2)
    gl = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "gripper_left_link")
    gr = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "gripper_right_link")
    placer = ScriptedPlacerReal(env, release_ticks_max=hold_steps) if task == "stack" else None

    added_eps = 0
    added_trans = 0
    obs_keys = ["observation", "achieved_goal", "desired_goal"]

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        if placer is not None:
            placer.reset()
        phase = "approach"
        hold_t = 0
        ep_tr = []
        done = False
        info = {}
        while not done:
            if task == "grasp":
                ca = env.data.qpos[env.cube_a_qpos:env.cube_a_qpos + 3]
                pm = 0.5 * (env.data.xpos[gl] + env.data.xpos[gr])
                xy = np.hypot(pm[0] - ca[0], pm[1] - ca[1])
                if phase == "approach":
                    b = {k: np.asarray(v)[None] for k, v in obs.items()}
                    act, _ = model.predict(b, deterministic=True)
                    act = np.asarray(act[0], dtype=np.float32)
                    if xy < 0.022 and pm[2] < (-0.12 + 0.098) and act[3] < 0.0:
                        phase = "close_hold"
                        hold_t = 0
                        act = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
                    else:
                        act[3] = 1.0
                elif phase == "close_hold":
                    hold_t += 1
                    dxy = np.clip((ca[:2] - pm[:2]) / env.pos_action_scale, -0.15, 0.15)
                    act = np.array([dxy[0], dxy[1], 0.0, -1.0], dtype=np.float32)
                    if hold_t >= hold_steps:
                        phase = "lift"
                else:
                    d = env._desired_goal - ca
                    a3 = np.clip(d / env.pos_action_scale, -0.6, 0.6)
                    act = np.array([a3[0], a3[1], max(a3[2], 0.45), -1.0], dtype=np.float32)
            else:
                act = np.asarray(placer.act(obs), dtype=np.float32)

            nobs, rew, term, trunc, info = env.step(act)
            ep_tr.append((obs, nobs, act, rew, term))
            obs = nobs
            done = term or trunc

        if info.get("is_success", False):
            added_eps += 1
            for (o, no, a, r, t) in ep_tr:
                oo = {k: np.asarray(o[k])[None].copy() for k in obs_keys}
                noo = {k: np.asarray(no[k])[None].copy() for k in obs_keys}
                model.replay_buffer.add(oo, noo, a[None].copy(), np.array([float(r)]), np.array([bool(t)]), [{}])
            added_trans += len(ep_tr)
            if added_eps >= 45:
                break

    env.close()
    print(f"[auto-dagger] grip={grip_sec}s: {added_eps}/{ep + 1} clean demos ({added_trans} transitions) added", flush=True)
    return added_eps, added_trans


class CurriculumCallback(BaseCallback):
    def __init__(self, task, scene, grip_sec, is_final, out_dir, gist_id, status_obj,
                 eval_every=20_000, n_eval=5, graduate_rate=0.80, graduate_streak=2, terminal_bank=""):
        super().__init__()
        self.task = task
        self.scene = scene
        self.grip_sec = grip_sec
        self.is_final = is_final
        self.out_dir = out_dir
        self.gist_id = gist_id
        self.status_obj = status_obj
        self.eval_every = eval_every
        self.n_eval = n_eval
        self.graduate_rate = graduate_rate
        self.graduate_streak = graduate_streak
        self.terminal_bank = terminal_bank
        self.streak = 0
        self.history = []
        os.makedirs(out_dir, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps > 0 and self.num_timesteps % self.eval_every < self.model.n_envs:
            return self._do_eval()
        return True

    def _do_eval(self) -> bool:
        env = _make_env(self.task, self.scene, self.grip_sec, is_final=self.is_final, terminal_bank=self.terminal_bank)
        succs, rews, togs, lens = [], [], [], []
        for ep in range(self.n_eval):
            obs, _ = env.reset(seed=30_000 + ep)
            done = False
            ep_r = 0.0
            st = 0
            info = {}
            while not done:
                b = {k: np.asarray(v)[None] for k, v in obs.items()}
                act, _ = self.model.predict(b, deterministic=True)
                obs, r, term, trunc, info = env.step(act[0])
                ep_r += float(r)
                st += 1
                done = term or trunc
            succs.append(1.0 if info.get("is_success") else 0.0)
            rews.append(ep_r)
            togs.append(info.get("grip_toggles", 0))
            lens.append(st)
        env.close()

        sr = float(np.mean(succs))
        mr = float(np.mean(rews))
        mt = float(np.mean(togs))
        ml = float(np.mean(lens))
        self.history.append([int(self.num_timesteps), sr, mr, mt, ml])
        print(f"[curr-eval] grip={self.grip_sec}s t={self.num_timesteps} succ={sr:.2f} rew={mr:.1f} toggles={mt:.1f} steps={ml:.1f}", flush=True)

        ck_name = f"curr_{self.task}_{int(round(self.grip_sec*10))}ds_{self.num_timesteps}.zip"
        ck_path = os.path.join(self.out_dir, ck_name)
        self.model.save(ck_path)

        # Update stage history + sync to gist
        stage_key = f"{self.grip_sec:.1f}s"
        self.status_obj["stages"][stage_key]["evals"] = self.history
        self.status_obj["stages"][stage_key]["last_succ"] = sr
        self.status_obj["stages"][stage_key]["last_toggles"] = mt
        self.status_obj["stages"][stage_key]["last_steps"] = ml
        self.status_obj["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        files = {
            "ckpt_latest.txt": {"content": ck_name},
            "ckpt_latest_zip.b64": {"content": base64.b64encode(open(ck_path, "rb").read()).decode("ascii")},
            "eval_history.json": {"content": json.dumps(self.history)},
            "curriculum_status.json": {"content": json.dumps(self.status_obj, indent=2)},
        }
        _gist_patch(self.gist_id, files)

        if (not self.is_final) and sr >= self.graduate_rate:
            self.streak += 1
            if self.streak >= self.graduate_streak:
                print(f"[curr] GRADUATED grip={self.grip_sec}s early at t={self.num_timesteps} (succ={sr:.2f} x{self.streak})", flush=True)
                return False
        else:
            self.streak = 0
        return True


def _refresh_entropy(model, min_ent=0.03):
    """Ensure SAC entropy coefficient has enough exploration energy for the new stage."""
    try:
        if hasattr(model, "log_ent_coef") and model.log_ent_coef is not None:
            cur = float(torch.exp(model.log_ent_coef.detach()).item())
            if cur < min_ent:
                with torch.no_grad():
                    model.log_ent_coef.fill_(math.log(min_ent))
                print(f"[curr] refreshed ent_coef: {cur:.5f} -> {min_ent}", flush=True)
    except Exception as e:
        print(f"[curr] ent_coef refresh note: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["grasp", "stack"], required=True)
    ap.add_argument("--scene", default="/content/work/scene_lime_real.xml")
    ap.add_argument("--gist", default="")
    ap.add_argument("--seed-ckpt", default="")
    ap.add_argument("--stages", default="0.3,0.8,1.4,2.0")
    ap.add_argument("--steps", default="60000,80000,100000,150000")
    ap.add_argument("--eval-every", type=int, default=20_000)
    ap.add_argument("--out", default="/content/work/artifacts_curr")
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--dagger-eps", type=int, default=100)
    ap.add_argument("--terminal-bank", default="")
    args = ap.parse_args()

    stage_secs = [float(x) for x in args.stages.split(",")]
    stage_steps = [int(x) for x in args.steps.split(",")]
    assert len(stage_secs) == len(stage_steps)

    gist_id = args.gist or os.environ.get("ARTIFACT_GIST", "")
    os.makedirs(args.out, exist_ok=True)

    cur_ckpt = args.seed_ckpt if (args.seed_ckpt and os.path.exists(args.seed_ckpt)) else None
    if cur_ckpt is None and gist_id:
        cur_ckpt = _fetch_seed_ckpt(gist_id, os.path.join(args.out, "seed_init.zip"))

    status_obj = {
        "task": args.task,
        "stages_plan": stage_secs,
        "steps_plan": stage_steps,
        "gamma": args.gamma,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stages": {},
    }

    for idx, (gsec, nsteps) in enumerate(zip(stage_secs, stage_steps)):
        is_final = (idx == len(stage_secs) - 1)
        skey = f"{gsec:.1f}s"
        print(f"\n================ CURRICULUM {args.task} STAGE {idx+1}/{len(stage_secs)}: grip={gsec}s ({nsteps} steps) ================", flush=True)
        status_obj["current_stage"] = skey
        status_obj["stages"][skey] = {
            "state": "running", "grip_sec": gsec, "max_steps": nsteps,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _gist_patch(gist_id, {"curriculum_status.json": {"content": json.dumps(status_obj, indent=2)}})

        venv = DummyVecEnv([lambda g=gsec, f=is_final: _make_env(args.task, args.scene, g, is_final=f, terminal_bank=args.terminal_bank)])
        if cur_ckpt and os.path.exists(cur_ckpt):
            model = SAC.load(
                cur_ckpt, env=venv,
                replay_buffer_class=HerReplayBuffer,
                replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
                custom_objects={"gamma": args.gamma},
                verbose=1,
            )
            model.gamma = args.gamma
            _refresh_entropy(model, min_ent=0.03)
            print(f"[curr] loaded {cur_ckpt} (gamma={model.gamma})", flush=True)
        else:
            model = SAC(
                "MultiInputPolicy", venv,
                replay_buffer_class=HerReplayBuffer,
                replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
                gamma=args.gamma, learning_rate=3e-4, batch_size=256, buffer_size=1_000_000, verbose=1,
            )
            print(f"[curr] fresh SAC+HER gamma={args.gamma}", flush=True)

        # Auto-DAgger: prefill clean 1-toggle demos for THIS stage's grip_sec
        if args.dagger_eps > 0:
            de, dt = _auto_dagger_prefill(model, args.task, args.scene, gsec, is_final,
                                          n_episodes=args.dagger_eps, seed0=20_000 + idx * 1000,
                                          terminal_bank=args.terminal_bank)
            status_obj["stages"][skey]["dagger_demos"] = [de, dt]

        stage_dir = os.path.join(args.out, f"s{idx+1}_{int(round(gsec*10))}ds")
        cb = CurriculumCallback(
            args.task, args.scene, gsec, is_final, stage_dir, gist_id, status_obj,
            eval_every=args.eval_every, n_eval=5, graduate_rate=0.80, graduate_streak=2,
            terminal_bank=args.terminal_bank,
        )
        model.learn(total_timesteps=nsteps, callback=cb, reset_num_timesteps=True)

        final_stage_ckpt = os.path.join(stage_dir, f"final_{args.task}_{int(round(gsec*10))}ds.zip")
        model.save(final_stage_ckpt)
        cb._do_eval()  # final eval + sync at stage end
        cur_ckpt = final_stage_ckpt
        status_obj["stages"][skey]["state"] = "completed"
        status_obj["stages"][skey]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _gist_patch(gist_id, {"curriculum_status.json": {"content": json.dumps(status_obj, indent=2)}})
        venv.close()

    status_obj["current_stage"] = "ALL_DONE"
    status_obj["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _gist_patch(gist_id, {"curriculum_status.json": {"content": json.dumps(status_obj, indent=2)}})
    print("CURRICULUM-ALL-DONE", flush=True)


if __name__ == "__main__":
    main()
