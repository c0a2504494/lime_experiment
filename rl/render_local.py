"""Torch-free renderer — replays qpos trajectories and writes mp4. Windows/glfw.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "render_local")

import mujoco
import imageio.v2 as imageio


def render_task(task):
    d = np.load(os.path.join(WORK, f"traj_{task}.npz"))
    m = mujoco.MjModel.from_xml_path(os.path.join(WORK, "scene.xml"))
    data = mujoco.MjData(m)
    rnd = mujoco.Renderer(m, height=480, width=640)
    all_frames = []
    for ep in range(3):
        key = f"ep{ep}"
        if key not in d:
            continue
        succ = bool(d[f"ep{ep}_success"][0])
        qs = d[key]
        print(task, key, "success", succ, "frames", len(qs), flush=True)
        for q in qs:
            data.qpos[:] = q
            mujoco.mj_forward(m, data)
            rnd.update_scene(data, camera="overview")
            all_frames.append(rnd.render().copy())
        # 15-frame pause between episodes (0.75s at 20fps) as a visual separator
        all_frames.extend([all_frames[-1]] * 15)
    out = os.path.join(WORK, f"eval_{task}.mp4")
    imageio.mimsave(out, all_frames, fps=20)
    print(task, "VIDEO-DONE frames", len(all_frames), "->", out, flush=True)


render_task("grasp")
render_task("stack")
print("ALL-RENDER-DONE", flush=True)
