"""Staged automatic training pipeline for real TurtleBot3 Lime (-12cm floor + chassis/LiDAR avoidance).

Runs unattended through 3 stages in sequence, syncing checkpoints/evals to GitHub Gists every 25k
steps and writing stage progress to `pipeline_status.json` so progress is always visible & resumable:

  Stage 1: grasp_real continuation (+250k steps, warm-start from grasp_real 250k + clean demos)
  Stage 2: stack_strict_real fresh (250k steps, strict placement + collision avoidance + clean demos)
  Stage 3: stack_strict_real continuation (+250k steps, warm-start from Stage 2 -> total 500k)

Usage on Colab (detached):
  python -u run_staged_real.py --grasp-gist <ID> --stack-gist <ID> [--start-stage 1]
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request


WORK = "/content/work"
TOK_PATH = os.path.join(WORK, ".ghtok")


def _read_tok():
    return open(TOK_PATH, encoding="utf-8").read().strip()


def _gist_get(gist_id):
    req = urllib.request.Request(
        f"https://api.github.com/gists/{gist_id}",
        headers={"Authorization": "Bearer " + _read_tok(), "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def _gist_patch(gist_id, files_dict):
    try:
        body = json.dumps({"files": files_dict}).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.github.com/gists/{gist_id}",
            data=body,
            method="PATCH",
            headers={
                "Authorization": "Bearer " + _read_tok(),
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            r.read()
    except Exception as e:
        print(f"[pipeline] status patch warning: {e}", flush=True)


def _download_gist_b64(gist_id, filename, dest_path):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 10_000:
        print(f"[pipeline] reuse existing {dest_path} ({os.path.getsize(dest_path)} bytes)", flush=True)
        return True
    try:
        g = _gist_get(gist_id)
        f = g["files"].get(filename)
        if not f:
            print(f"[pipeline] {filename} not in gist {gist_id}", flush=True)
            return False
        if f.get("truncated"):
            req = urllib.request.Request(f["raw_url"], headers={"Authorization": "Bearer " + _read_tok()})
            with urllib.request.urlopen(req, timeout=300) as r2:
                content = r2.read().decode("utf-8")
        else:
            content = f["content"]
        data = base64.b64decode(content)
        with open(dest_path, "wb") as out:
            out.write(data)
        print(f"[pipeline] downloaded {filename} -> {dest_path} ({len(data)} bytes)", flush=True)
        return len(data) > 10_000
    except Exception as e:
        print(f"[pipeline] download {filename} failed: {e}", flush=True)
        return False


def _ensure_scene(scene_path, table_z=-0.12):
    if os.path.exists(scene_path) and os.path.getsize(scene_path) > 2000:
        print(f"[pipeline] scene ready: {scene_path}", flush=True)
        return
    cmd = [
        sys.executable, "build_scene.py",
        "--real-lime", "--table-z", str(table_z),
        "--urdf", os.path.join(WORK, "sara_arm.urdf"),
        "--out", scene_path,
    ]
    print("[pipeline] building scene:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=WORK, check=True)


def _run_stage(stage_num, name, task, steps, gist_id, scene_path, demos_path, out_dir, resume, status_gist, status):
    t0 = time.time()
    status["current_stage"] = stage_num
    status["current_name"] = name
    status["stages"][str(stage_num)] = {
        "name": name, "task": task, "steps": steps, "gist": gist_id,
        "state": "running", "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _gist_patch(status_gist, {"pipeline_status.json": {"content": json.dumps(status, indent=2)}})

    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ)
    env["ARTIFACT_GIST"] = gist_id
    env["MUJOCO_GL"] = "egl"

    cmd = [
        sys.executable, "-u", "train_sac_her.py",
        "--task", task,
        "--scene", scene_path,
        "--steps", str(steps),
        "--out", out_dir,
    ]
    if demos_path and os.path.exists(demos_path):
        cmd += ["--demos", demos_path]
    if resume:
        cmd += ["--resume"]

    log_path = os.path.join(WORK, f"stage{stage_num}_{task}.log")
    print(f"\n=== [STAGE {stage_num}] {name} | cmd: {' '.join(cmd)} ===", flush=True)
    with open(log_path, "w", encoding="utf-8") as logf:
        rc = subprocess.call(cmd, cwd=WORK, env=env, stdout=logf, stderr=subprocess.STDOUT)

    elapsed_min = round((time.time() - t0) / 60.0, 1)
    # Grab last eval lines for summary
    tail_evals = []
    if os.path.exists(log_path):
        for line in open(log_path, encoding="utf-8", errors="replace"):
            if "[eval]" in line:
                tail_evals.append(line.strip())
    status["stages"][str(stage_num)].update({
        "state": "completed" if rc == 0 else f"failed(rc={rc})",
        "rc": rc,
        "elapsed_min": elapsed_min,
        "last_eval": tail_evals[-1] if tail_evals else "",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    _gist_patch(status_gist, {"pipeline_status.json": {"content": json.dumps(status, indent=2)}})
    print(f"=== [STAGE {stage_num}] finished rc={rc} elapsed={elapsed_min}m last={tail_evals[-1] if tail_evals else 'none'} ===", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grasp-gist", required=True)
    ap.add_argument("--stack-gist", required=True)
    ap.add_argument("--scene", default=os.path.join(WORK, "scene_lime_real.xml"))
    ap.add_argument("--start-stage", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--stage1-steps", type=int, default=250_000)
    ap.add_argument("--stage2-steps", type=int, default=250_000)
    ap.add_argument("--stage3-steps", type=int, default=250_000)
    args = ap.parse_args()

    _ensure_scene(args.scene)

    grasp_demos = os.path.join(WORK, "demos_grasp_real.npz")
    stack_demos = os.path.join(WORK, "demos_stack_real.npz")

    if args.start_stage <= 1:
        if not _download_gist_b64(args.grasp_gist, "demos_grasp_real.b64", grasp_demos):
            subprocess.run([sys.executable, "make_grasp_demos.py", "--real-lime", "--episodes", "160", "--out", grasp_demos], cwd=WORK, check=True)

    if not _download_gist_b64(args.stack_gist, "demos_stack_real.b64", stack_demos):
        subprocess.run([sys.executable, "make_stack_demos.py", "--real-lime", "--episodes", "180", "--out", stack_demos], cwd=WORK, check=True)

    status = {
        "pipeline": "real_lime_3stage",
        "grasp_gist": args.grasp_gist,
        "stack_gist": args.stack_gist,
        "start_stage": args.start_stage,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stages": {},
    }

    if args.start_stage <= 1:
        _run_stage(
            1, "grasp_real_round2", "grasp_real", args.stage1_steps,
            args.grasp_gist, args.scene, grasp_demos,
            os.path.join(WORK, "artifacts_stage1"), resume=True,
            status_gist=args.stack_gist, status=status,
        )

    if args.start_stage <= 2:
        _run_stage(
            2, "stack_strict_real_round1", "stack_strict_real", args.stage2_steps,
            args.stack_gist, args.scene, stack_demos,
            os.path.join(WORK, "artifacts_stage2"), resume=False,
            status_gist=args.stack_gist, status=status,
        )

    if args.start_stage <= 3:
        _run_stage(
            3, "stack_strict_real_round2", "stack_strict_real", args.stage3_steps,
            args.stack_gist, args.scene, stack_demos,
            os.path.join(WORK, "artifacts_stage3"), resume=True,
            status_gist=args.stack_gist, status=status,
        )

    status["current_stage"] = "ALL_DONE"
    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _gist_patch(args.stack_gist, {"pipeline_status.json": {"content": json.dumps(status, indent=2)}})
    print("STAGED-PIPELINE-ALL-DONE", flush=True)


if __name__ == "__main__":
    main()
