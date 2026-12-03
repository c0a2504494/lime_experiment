"""Task 2 of the decomposed curriculum: STACK learning (start already holding cube A).

Episode starts with cube A grasped in the validated cradle-carry configuration,
cube B randomly placed on the table. Success: A stacked on B (same criteria as the
original env).

Initialization method (reproduces the validated physics path — do NOT shortcut):
  1. arm -> canonical vertical pinch pose GRASP_POSE (extracted from validate_pinch
     on the integrated scene) + small noise
  2. cube A teleported into the vertical grasp (padmid-relative, measured offset)
  3. gripper close + settle so friction seating occurs exactly as in validation
  4. joint-space interpolation to noisy carry pose over 120 steps — the cradle
     transition that lifts the cube to z~0.14 (validated in validate_stack)
  Directly teleporting the cube into the cradle pose does NOT work (cube falls out
  or gets squeezed out — measured 0/5 held in smoke test).

Known simplification (documented in AGENTS.md): the initial pose distribution is
canonical+noise, NOT the true terminal distribution of the grasp policy. Once task 1
is trained, record its terminal states and use them here for distribution matching.
"""
import os
import numpy as np
import mujoco

from env_lime_cube import LimeCubeStackEnv
from math import radians

# canonical carry pose (validated cradle carry: cube held at z~0.14)
CARRY_POSE = np.array([0.0, radians(23), radians(80), 0.0, -radians(14), 0.0])

# canonical vertical pinch grasp pose over cube at (0.17, 0) on legacy z=0 table
GRASP_POSE = np.array([0.0, 0.4569, 1.2681, 0.0001, 1.4166, 0.0])

# real TurtleBot3 Lime vertical pinch grasp pose over cube at (0.20, 0) on z=-0.12 floor
# (verified 0.0mm IK err, 5/5 held after cradle transition, 0/5 chassis/lidar collision)
GRASP_POSE_REAL = np.array([0.0, 1.1652, 1.1887, 0.0, 0.7877, 0.0])

# measured padmid-to-cube-center offset at the moment of the closed grasp
GRASP_OFFSET_Z = 0.0217


class LimeStackEnv(LimeCubeStackEnv):
    def __init__(self, scene_xml_path, max_steps=100, pose_noise=0.05, terminal_bank="", **kw):
        super().__init__(scene_xml_path, max_steps=max_steps, **kw)
        self.pose_noise = pose_noise
        self._gl = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper_left_link")
        self._gr = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper_right_link")
        self._term_bank = None
        if terminal_bank and os.path.exists(terminal_bank):
            tb = np.load(terminal_bank)
            self._term_bank = (tb["qpos"].copy(), tb["qvel"].copy(), tb["ctrl"].copy())

    def _padmid(self):
        return (self.data.xpos[self._gl] + self.data.xpos[self._gr]) / 2

    def reset(self, seed=None, options=None):
        # randomize cube B the same way as parent; cube A gets overridden below
        gym_obs, info = super().reset(seed=seed, options=options)
        rng = self.np_random

        # True terminal-distribution matching: start directly from a recorded grasp-policy
        # terminal state (zero handoff gap, no CARRY flip needed), AND randomize cube B
        # every reset so the policy generalizes to infinite unseen (A, B) pairs instead of
        # memorizing the 182 bank pairs.
        if self._term_bank is not None and len(self._term_bank[0]) > 0:
            qpos_b, qvel_b, ctrl_b = self._term_bank
            idx = int(rng.integers(0, len(qpos_b)))
            self.data.qpos[:] = qpos_b[idx]
            self.data.qvel[:] = qvel_b[idx]
            self.data.ctrl[:] = ctrl_b[idx]
            self.data.ctrl[self.grip_act_idx] = -0.010

            # Resample cube B across the full real_lime envelope (clear of chassis & held cube A)
            ax, ay = float(self.data.qpos[self.cube_a_qpos]), float(self.data.qpos[self.cube_a_qpos + 1])
            half = self.cube_size / 2.0
            for _ in range(100):
                r = rng.uniform(0.165, 0.240)
                th = rng.uniform(-np.pi / 4.0, np.pi / 4.0)
                bx, by = r * np.cos(th), r * np.sin(th)
                dx = max(0.0, bx - 0.104, -0.162 - bx)
                dy = max(0.0, abs(by) - 0.133)
                if np.hypot(dx, dy) > 0.048 and np.hypot(bx - ax, by - ay) > 0.065:
                    yb = rng.uniform(0.0, 2.0 * np.pi) if self.random_yaw else 0.0
                    bq = [np.cos(yb / 2.0), 0.0, 0.0, np.sin(yb / 2.0)]
                    self.data.qpos[self.cube_b_qpos:self.cube_b_qpos + 7] = [bx, by, self.table_z + half + 0.001] + bq
                    self.data.qvel[self.cube_b_dof:self.cube_b_dof + 6] = 0
                    break

            mujoco.mj_forward(self.model, self.data)
            for _ in range(5):
                mujoco.mj_step(self.model, self.data)
            cb_pos = self.data.qpos[self.cube_b_qpos:self.cube_b_qpos + 3].copy()
            self._desired_goal = cb_pos + np.array([0, 0, self.cube_size])
            self._step_count = 0
            self._prev_grip_open = False
            self._prev_action = None
            self._grip_toggles = 0
            return self.make_obs(), info

        # measured 2026-11-25: the parent's random cube B can land on/near the canonical
        # grasp point — seeds with dist < 45mm ALL failed init (B collides with A during close).
        # Resample B until clear of the grasp region (and chassis corners for real_lime).
        half = self.cube_size / 2.0
        is_real = (self.spawn_mode == "real_lime" or self.table_z < -0.05)
        gx, gy = (0.20, 0.0) if is_real else (0.17, 0.0)
        while True:
            b = self.data.qpos[self.cube_b_qpos:self.cube_b_qpos + 2]
            if np.hypot(b[0] - gx, b[1] - gy) > 0.075:
                break
            if self.spawn_mode == "real_lime":
                for _ in range(50):
                    r = rng.uniform(0.165, 0.240)
                    th = rng.uniform(-np.pi / 4.0, np.pi / 4.0)
                    bx, by = r * np.cos(th), r * np.sin(th)
                    dx = max(0.0, bx - 0.104, -0.162 - bx)
                    dy = max(0.0, abs(by) - 0.133)
                    if np.hypot(dx, dy) > 0.048:
                        break
            elif self.spawn_mode == "polar":
                r = rng.uniform(0.13, 0.26)
                th = rng.uniform(-np.pi / 3.0, np.pi / 3.0)
                bx, by = r * np.cos(th), r * np.sin(th)
            else:
                bx = rng.uniform(0.13, 0.22)
                by = rng.uniform(-0.12, 0.12)
            if self.random_yaw:
                yb = rng.uniform(0.0, 2.0 * np.pi)
                bq = [np.cos(yb / 2.0), 0.0, 0.0, np.sin(yb / 2.0)]
            else:
                bq = [1, 0, 0, 0]
            self.data.qpos[self.cube_b_qpos:self.cube_b_qpos + 7] = [bx, by, self.table_z + half + 0.001] + bq
            self.data.qvel[self.cube_b_dof:self.cube_b_dof + 6] = 0
        mujoco.mj_forward(self.model, self.data)

        # 1. arm to the canonical vertical pinch pose. NOTE: no noise here —
        # measured 2026-11-25: even +-0.02 rad joint noise tilts the fingers off
        # vertical and breaks the face-contact grasp (init hold rate drops to 3/5).
        # Distribution spread comes from the carry-pose noise + xy jitter instead.
        q_grasp = np.clip(GRASP_POSE_REAL if is_real else GRASP_POSE, self.arm_qmin, self.arm_qmax)
        self.data.qpos[self.arm_qpos_adr] = q_grasp
        self.data.ctrl[self.arm_act_idx] = q_grasp
        self.data.qvel[self.arm_dof_adr] = 0
        self.data.ctrl[self.grip_act_idx] = 0.019
        # let the arm settle under gravity
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)

        # 2. teleport cube A RESTING ON THE SURFACE inside the straddle
        pm = self._padmid()
        jitter = rng.uniform(-0.0015, 0.0015, size=2)
        if self.random_yaw:
            ya = rng.uniform(0.0, 2.0 * np.pi)
            aq = [np.cos(ya / 2.0), 0.0, 0.0, np.sin(ya / 2.0)]
        else:
            aq = [1, 0, 0, 0]
        self.data.qpos[self.cube_a_qpos:self.cube_a_qpos + 7] = [
            pm[0] + jitter[0], pm[1] + jitter[1], self.table_z + self.cube_size / 2 + 0.0002,
        ] + aq
        self.data.qvel[self.cube_a_dof:self.cube_a_dof + 6] = 0
        mujoco.mj_forward(self.model, self.data)

        # 3. close gripper and settle — friction seating (validated physics path)
        self.data.ctrl[self.grip_act_idx] = 0.0
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)
        self.data.ctrl[self.grip_act_idx] = -0.010
        for _ in range(300):
            mujoco.mj_step(self.model, self.data)

        # 4. cradle transition: joint-space interpolation to noisy carry pose
        noise_scale = self.pose_noise * (3.0 if getattr(self, "diverse_init", False) else 1.0)
        cnoise = rng.uniform(-noise_scale, noise_scale, size=6)
        q_carry = np.clip(CARRY_POSE + cnoise, self.arm_qmin, self.arm_qmax)
        q0 = self.data.ctrl[self.arm_act_idx].copy()
        for i in range(120):
            a = (i + 1) / 120
            self.data.ctrl[self.arm_act_idx] = q0 + (q_carry - q0) * a
            mujoco.mj_step(self.model, self.data)
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)

        # desired goal: cube A stacked on cube B
        cb_pos = self.data.qpos[self.cube_b_qpos:self.cube_b_qpos + 3].copy()
        self._desired_goal = cb_pos + np.array([0, 0, self.cube_size])
        self._step_count = 0
        self._prev_grip_open = False  # starts holding cube A with closed gripper (-0.010)
        self._prev_action = None
        self._grip_toggles = 0
        return self.make_obs(), info

    def held(self):
        """debug helper: is cube A plausibly held (well above table)?"""
        return bool(self.data.qpos[self.cube_a_qpos + 2] > self.table_z + 0.05)
