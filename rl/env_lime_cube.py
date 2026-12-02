"""Lime (SARA arm) cube-stacking environment for MuJoCo + Gymnasium + HER.

Goal-conditioned environment: pick cube_a and stack it on cube_b.
Action: 4D = (EE delta xyz scaled, gripper open/close command).
Control: differential IK (damped least squares, position + fixed downward orientation).

Observation layout (shared with the future ROS2 real-robot node  Ekeep make_obs identical):
  qpos_arm (8), qvel_arm (8), ee pos+quat (7),
  cube_a pos+quat+linvel+angvel (13), cube_b same (13),
  ee->a vec (3), a->b vec (3)  => 55 dims
achieved_goal: cube_a position (3)
desired_goal:  cube_b position + one cube height (3)
"""
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


CUBE_SIZE = 0.057


def _quat2mat(quat):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, quat)
    return m.reshape(3, 3)


def _mat2quat(mat):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat.flatten())
    return q


class LimeCubeStackEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        scene_xml_path,
        frame_skip=25,          # 0.002 * 25 = 50 ms -> 20 Hz policy
        max_steps=100,          # 5 s episodes at 20 Hz
        pos_action_scale=0.05,  # m per unit action
        ik_damping=1e-2,
        success_xy_tol=0.025,
        success_z_tol=0.015,
        randomize=True,
        spawn_mode="rect",   # "rect" | "polar" | "polar_wide" | "real_lime"
        random_yaw=False,    # cube yaw fully random 0-360 (real-table realism; required for wide-angle grasping)
        diverse_init=False,  # stack: widen carry-pose init noise x3 (chain handoff distribution coverage)
        table_z=0.0,         # surface z in link1 frame (0.0 legacy table | -0.12 real TurtleBot3 Lime floor)
        collision_penalty=0.0,  # per-step reward penalty on contact with chassis/lidar/realsense/wheels/table
        floor_clearance=0.022,  # min ee_site height above table_z (pad/palm extend ~11mm below ee_site + gravity sag)
        grip_open_sec=0.0,      # seconds for full gripper stroke (-0.010 -> +0.019); 0.0 = instant legacy
        grip_close_sec=None,    # seconds for full close (+0.019 -> -0.010); None = same as grip_open_sec
        grip_toggle_penalty=0.0,  # reward penalty per gripper open/close switch (suppresses chatter/wasted opens)
        action_penalty=0.0,     # reward penalty on EE action norm^2 + jerk^2 (encourages shortest smooth path)
        cube_size=CUBE_SIZE,
        obs_noise_pos=0.004,  # std of gaussian noise on observed cube positions (m).
                              # 4mm ~ realistic color-segmentation perception error.
                              # Set 0.0 for ground-truth observations.
        render_width=640,
        render_height=480,
        camera="overview",
    ):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(scene_xml_path)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.pos_action_scale = pos_action_scale
        self.ik_damping = ik_damping
        self.success_xy_tol = success_xy_tol
        self.success_z_tol = success_z_tol
        self.randomize = randomize
        self.spawn_mode = spawn_mode
        self.random_yaw = random_yaw
        self.diverse_init = diverse_init
        self.table_z = table_z
        self.collision_penalty = collision_penalty
        self.floor_clearance = floor_clearance
        self.grip_open_sec = float(grip_open_sec)
        self.grip_close_sec = float(grip_open_sec if grip_close_sec is None else grip_close_sec)
        self.grip_toggle_penalty = float(grip_toggle_penalty)
        self.action_penalty = float(action_penalty)
        self.obs_noise_pos = obs_noise_pos
        self.cube_size = cube_size
        self.camera = camera
        self.render_width = render_width
        self.render_height = render_height

        # --- indices -------------------------------------------------------
        self.arm_joint_names = [f"joint{i}" for i in range(1, 7)]
        self.arm_qpos_idx = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in self.arm_joint_names
        ])
        # joint id -> qpos address
        self.arm_qpos_adr = self.model.jnt_qposadr[self.arm_qpos_idx]
        self.arm_dof_adr = self.model.jnt_dofadr[self.arm_qpos_idx]

        jid_gl = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "gripper_left_joint")
        jid_gr = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "gripper_right_joint")
        self.grip_qpos_adr = np.array([self.model.jnt_qposadr[jid_gl], self.model.jnt_qposadr[jid_gr]])
        self.grip_dof_adr = np.array([self.model.jnt_dofadr[jid_gl], self.model.jnt_dofadr[jid_gr]])

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.cube_a_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube_a")
        self.cube_b_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube_b")
        self.cube_a_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_a_free")
        self.cube_b_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_b_free")
        self.cube_a_qpos = self.model.jnt_qposadr[self.cube_a_jnt]
        self.cube_b_qpos = self.model.jnt_qposadr[self.cube_b_jnt]
        self.cube_a_dof = self.model.jnt_dofadr[self.cube_a_jnt]
        self.cube_b_dof = self.model.jnt_dofadr[self.cube_b_jnt]

        # actuator indices: joints 1-6 position actuators, then gripper
        self.arm_act_idx = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"joint{i}_pos")
            for i in range(1, 7)
        ])
        self.grip_act_idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper_pos")

        # joint limits for clamping IK targets
        self.arm_qmin = self.model.jnt_range[self.arm_qpos_idx, 0]
        self.arm_qmax = self.model.jnt_range[self.arm_qpos_idx, 1]

        # Robot body obstacle geoms (present in real_lime scene) for collision monitoring/penalty
        obs_names = ("chassis_col", "lidar_col", "realsense_col", "wheel_l_col", "wheel_r_col")
        self._robot_body_geoms = frozenset(
            gid for n in obs_names
            if (gid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)) >= 0
        )
        self._table_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self._cube_geoms = frozenset(
            gid for n in ("cube_a_geom", "cube_b_geom")
            if (gid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)) >= 0
        )
        self._pad_geoms = [
            gid for n in ("pad_l", "pad_r")
            if (gid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)) >= 0
        ]

        # fixed downward gripper orientation target: gripper z axis -> world -z.
        # Determined at reset from the home pose (see _set_home).
        self.ee_target_quat = np.array([1.0, 0.0, 0.0, 0.0])

        # action space: (dx, dy, dz, gripper) in [-1, 1]
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

        obs_dim = 8 + 8 + 7 + 13 + 13 + 3 + 3
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float64),
            "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float64),
            "desired_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float64),
        })

        self._step_count = 0
        self._prev_grip_open = None
        self._prev_action = None
        self._grip_toggles = 0
        self._renderer = None
        self._home_key_qpos = np.array([0.0, 0.1396, 0.903, 0.0, 1.7813, -0.0])  # fwd-tilt grasp-ready pose

    # ---------------------------------------------------------------- utils
    def _ee_pos_quat(self):
        pos = self.data.site_xpos[self.ee_site_id].copy()
        mat = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        quat = _mat2quat(mat)
        return pos, quat

    def _cube_state(self, qpos_adr, dof_adr):
        pos = self.data.qpos[qpos_adr:qpos_adr + 3].copy()
        quat = self.data.qpos[qpos_adr + 3:qpos_adr + 7].copy()
        linvel = self.data.qvel[dof_adr:dof_adr + 3].copy()
        angvel = self.data.qvel[dof_adr + 3:dof_adr + 6].copy()
        return pos, quat, linvel, angvel

    def make_obs(self):
        qpos_arm = self.data.qpos[self.arm_qpos_adr]
        qpos_grip = self.data.qpos[self.grip_qpos_adr]
        qvel_arm = self.data.qvel[self.arm_dof_adr]
        qvel_grip = self.data.qvel[self.grip_dof_adr]
        ee_pos, ee_quat = self._ee_pos_quat()
        ca = self._cube_state(self.cube_a_qpos, self.cube_a_dof)
        cb = self._cube_state(self.cube_b_qpos, self.cube_b_dof)
        ca_pos_true = ca[0].copy()  # achieved_goal must stay TRUE for correct HER credit assignment
        # observation noise: models real perception error (color segmentation on the real
        # robot is expected ~few mm). Applied to cube positions AND derived relative vectors
        # consistently. achieved/desired goals stay TRUE so reward/HER credit assignment is
        # unaffected. Orientation noise is a TODO (v1: position only).
        if self.obs_noise_pos > 0.0:
            ca = (ca[0] + np.random.normal(0, self.obs_noise_pos, 3), ca[1], ca[2], ca[3])
            cb = (cb[0] + np.random.normal(0, self.obs_noise_pos, 3), cb[1], cb[2], cb[3])
        obs = np.concatenate([
            qpos_arm, qpos_grip,
            qvel_arm, qvel_grip,
            ee_pos, ee_quat,
            ca[0], ca[1], ca[2], ca[3],
            cb[0], cb[1], cb[2], cb[3],
            ca[0] - ee_pos,
            cb[0] - ca[0],
        ])
        return {
            "observation": obs.astype(np.float64),
            "achieved_goal": ca_pos_true.astype(np.float64),
            "desired_goal": self._desired_goal.astype(np.float64),
        }

    # ------------------------------------------------------------- HER hook
    def compute_reward(self, achieved_goal, desired_goal, info):
        # sparse: 0 on success, -1 otherwise (vectorized for HER).
        # MUST match _is_success: xy within tol AND z-offset within tol of one cube height.
        achieved_goal = np.atleast_2d(achieved_goal)
        desired_goal = np.atleast_2d(desired_goal)
        xy = np.linalg.norm(achieved_goal[:, :2] - desired_goal[:, :2], axis=-1)
        zdiff = achieved_goal[:, 2] - (desired_goal[:, 2] - self.cube_size)
        ok = (xy < self.success_xy_tol) & (np.abs(zdiff - self.cube_size) < self.success_z_tol)
        reward = np.where(ok, 0.0, -1.0)
        return reward if reward.size > 1 else reward[0]

    def _is_success(self):
        ca = self._cube_state(self.cube_a_qpos, self.cube_a_dof)
        cb = self._cube_state(self.cube_b_qpos, self.cube_b_dof)
        xy = np.linalg.norm(ca[0][:2] - cb[0][:2])
        zdiff = ca[0][2] - cb[0][2]
        # cube_a resting one cube-height above cube_b center
        return bool(xy < self.success_xy_tol and abs(zdiff - self.cube_size) < self.success_z_tol)

    # ------------------------------------------------------------------- IK
    def _ik_step(self, target_pos, target_quat):
        """One damped-least-squares IK iteration; writes position-actuator targets."""
        ee_pos, ee_quat = self._ee_pos_quat()
        err_p = target_pos - ee_pos

        # rotational error in world frame: small-angle cross-product form
        r_cur = _quat2mat(ee_quat)
        r_des = _quat2mat(target_quat)
        err_r = 0.5 * (
            np.cross(r_cur[:, 0], r_des[:, 0])
            + np.cross(r_cur[:, 1], r_des[:, 1])
            + np.cross(r_cur[:, 2], r_des[:, 2])
        )
        err = err_p  # position-only IK (rotation control destabilized tracking; revisit)

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)
        J = jacp[:, self.arm_dof_adr]  # 3x6 — position-only IK

        lam = self.ik_damping
        dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(3), err)
        dq = np.clip(dq, -0.5, 0.5)

        q_now = self.data.qpos[self.arm_qpos_adr].copy()
        q_target = np.clip(q_now + dq, self.arm_qmin, self.arm_qmax)
        self.data.ctrl[self.arm_act_idx] = q_target

    # ------------------------------------------------------------ gymnasium
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._step_count = 0

        # home pose for the arm; capture its orientation as the fixed target
        self.data.qpos[self.arm_qpos_adr] = self._home_key_qpos
        self.data.qpos[self.grip_qpos_adr] = [0.019, 0.019]
        mujoco.mj_forward(self.model, self.data)
        _, home_quat = self._ee_pos_quat()
        self.ee_target_quat = home_quat

        # ctrl targets = current (no initial jump)
        self.data.ctrl[self.arm_act_idx] = self._home_key_qpos
        self.data.ctrl[self.grip_act_idx] = 0.019

        # --- cube randomization -------------------------------------------
        rng = self.np_random
        if self.randomize:
            while True:
                if self.spawn_mode == "polar":
                    # forward 120deg sector (theta +-60 from +x), radius 13-26cm —
                    # validated grasp envelope (scripted pinch succeeds 10-26cm at center)
                    def sample_polar():
                        r = rng.uniform(0.13, 0.26)
                        th = rng.uniform(-np.pi / 3.0, np.pi / 3.0)
                        return r * np.cos(th), r * np.sin(th)
                    ax, ay = sample_polar()
                    bx, by = sample_polar()
                elif self.spawn_mode == "polar_wide":
                    # wide-angle curriculum: 70% outer edges (+-30..60 deg), 30% center (+-0..30 deg)
                    r_a = rng.uniform(0.13, 0.26)
                    if rng.random() < 0.70:
                        sign = -1.0 if rng.random() < 0.5 else 1.0
                        th_a = sign * rng.uniform(np.pi / 6.0, np.pi / 3.0)
                    else:
                        th_a = rng.uniform(-np.pi / 6.0, np.pi / 6.0)
                    ax, ay = r_a * np.cos(th_a), r_a * np.sin(th_a)
                    r_b = rng.uniform(0.13, 0.26)
                    th_b = rng.uniform(-np.pi / 3.0, np.pi / 3.0)
                    bx, by = r_b * np.cos(th_b), r_b * np.sin(th_b)
                elif self.spawn_mode == "real_lime":
                    # Real TurtleBot3 Lime safe reachable envelope at z=-12cm:
                    # r in [16.5, 24.0]cm, theta in [-45, +45]deg, clear of chassis box corners
                    def sample_real():
                        for _ in range(50):
                            r = rng.uniform(0.165, 0.240)
                            th = rng.uniform(-np.pi / 4.0, np.pi / 4.0)
                            px, py = r * np.cos(th), r * np.sin(th)
                            # distance to chassis box x in [-0.162, 0.104], y in [-0.133, 0.133]
                            dx = max(0.0, px - 0.104, -0.162 - px)
                            dy = max(0.0, abs(py) - 0.133)
                            if np.hypot(dx, dy) > 0.048:
                                return px, py
                        return 0.20, 0.0
                    ax, ay = sample_real()
                    bx, by = sample_real()
                else:
                    ax = rng.uniform(0.13, 0.22)
                    ay = rng.uniform(-0.12, 0.12)
                    bx = rng.uniform(0.13, 0.22)
                    by = rng.uniform(-0.12, 0.12)
                max_sep = 0.14 if self.spawn_mode in ("polar_wide", "real_lime") else 0.12
                if 0.075 < np.hypot(ax - bx, ay - by) < max_sep:
                    break
            jitter = lambda: rng.uniform(-0.005, 0.005, size=2)
        else:
            ax, ay, bx, by = 0.20, -0.08, 0.20, 0.10
            jitter = lambda: np.zeros(2)

        half = self.cube_size / 2.0
        for qadr, (x, y) in [(self.cube_a_qpos, (ax, ay)), (self.cube_b_qpos, (bx, by))]:
            jx, jy = jitter()
            if self.random_yaw and self.randomize:
                # fully random table yaw 0-360: quat wxyz for rotation about world z
                yaw = rng.uniform(0.0, 2.0 * np.pi)
                quat = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
            else:
                quat = [1.0, 0.0, 0.0, 0.0]
            self.data.qpos[qadr:qadr + 7] = [x + jx, y + jy, self.table_z + half + 0.001] + quat

        # friction / mass domain randomization (in-place model edit)
        if self.randomize:
            slide = rng.uniform(0.3, 1.0)
            mass = rng.uniform(0.070, 0.105)
            for body in (self.cube_a_body, self.cube_b_body):
                geom_adr = self.model.body_geomadr[body]
                self.model.geom_friction[geom_adr, 0] = slide
                self.model.body_mass[body] = mass

        mujoco.mj_forward(self.model, self.data)
        # settle
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        # desired goal: cube_a stacked on cube_b
        cb_pos = self.data.qpos[self.cube_b_qpos:self.cube_b_qpos + 3].copy()
        self._desired_goal = cb_pos + np.array([0, 0, self.cube_size])
        self._prev_grip_open = bool(float(self.data.ctrl[self.grip_act_idx]) > 0.0)
        self._prev_action = None
        self._grip_toggles = 0
        return self.make_obs(), {}

    def _has_body_collision(self):
        if not self._robot_body_geoms:
            return False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 in self._robot_body_geoms or c.geom2 in self._robot_body_geoms:
                return True
            if self._table_geom >= 0 and (c.geom1 == self._table_geom or c.geom2 == self._table_geom):
                other = c.geom2 if c.geom1 == self._table_geom else c.geom1
                if other not in self._cube_geoms:
                    return True
        return False

    def _pad_min_z(self):
        """Lowest world-z across gripper pads (used for hard floor non-penetration guard)."""
        if not self._pad_geoms:
            return self._ee_pos_quat()[0][2] - 0.012
        lo = 1e9
        for gid in self._pad_geoms:
            R = self.data.geom_xmat[gid].reshape(3, 3)
            sz = self.model.geom_size[gid]
            z_bot = self.data.geom_xpos[gid][2] - (abs(R[2, 0]) * sz[0] + abs(R[2, 1]) * sz[1] + abs(R[2, 2]) * sz[2])
            if z_bot < lo:
                lo = z_bot
        return float(lo)

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        ee_pos, _ = self._ee_pos_quat()
        target_pos = ee_pos + action[:3] * self.pos_action_scale
        # Floor safety clamp: keep ee_site above table_z + floor_clearance, AND if actual pad
        # bottom dips within 5mm of floor (e.g. gravity sag / wrist tilt), lift target_pos[2].
        min_ee_z = self.table_z + (self.floor_clearance if self._robot_body_geoms else 0.01)
        target_pos[2] = max(target_pos[2], min_ee_z)

        grip_cmd = action[3]  # -1 close .. +1 open
        cur_grip_open = bool(grip_cmd > 0.0)
        grip_toggled = (self._prev_grip_open is not None and cur_grip_open != self._prev_grip_open)
        if grip_toggled:
            self._grip_toggles += 1
        self._prev_grip_open = cur_grip_open
        grip_target = 0.019 if cur_grip_open else -0.010

        # several IK iterations + physics steps within one policy step
        n_sub = 5
        sub_phys = self.frame_skip // n_sub
        dt_sub = self.model.opt.timestep * sub_phys
        body_col = False
        for _ in range(n_sub):
            # Rate-limit gripper travel to realistic open/close seconds (full stroke = 0.029m)
            cur_g = float(self.data.ctrl[self.grip_act_idx])
            sec = self.grip_open_sec if grip_target > cur_g else self.grip_close_sec
            if sec > 0.0:
                max_dg = 0.029 * (dt_sub / sec)
                self.data.ctrl[self.grip_act_idx] = cur_g + float(np.clip(grip_target - cur_g, -max_dg, max_dg))
            else:
                self.data.ctrl[self.grip_act_idx] = grip_target

            if self._robot_body_geoms:
                pad_z = self._pad_min_z()
                pad_margin = self.table_z + 0.008  # 8mm above floor (clears palm tip 2.4mm below pad)
                cur_ee_z = self._ee_pos_quat()[0][2]
                if pad_z < pad_margin:
                    target_pos[2] = max(target_pos[2], cur_ee_z + (pad_margin - pad_z) + 0.006)
                else:
                    target_pos[2] = max(target_pos[2], cur_ee_z - (pad_z - pad_margin))
            self._ik_step(target_pos, self.ee_target_quat)
            for _ in range(sub_phys):
                mujoco.mj_step(self.model, self.data)
            if self._has_body_collision():
                body_col = True

        self._step_count += 1
        success = self._is_success() and not body_col
        terminated = success
        truncated = self._step_count >= self.max_steps
        reward = 0.0 if success else -1.0
        if body_col and self.collision_penalty > 0.0:
            reward -= self.collision_penalty
        # First open/close transition is necessary (close to grasp or open to release);
        # only penalize 2nd+ transitions (wasted chatter/re-opening).
        if grip_toggled and self._grip_toggles >= 2 and self.grip_toggle_penalty > 0.0:
            reward -= self.grip_toggle_penalty
        if self.action_penalty > 0.0:
            a3 = action[:3]
            effort = float(np.dot(a3, a3))
            if self._prev_action is not None:
                da3 = a3 - self._prev_action[:3]
                effort += 0.5 * float(np.dot(da3, da3))
            reward -= self.action_penalty * effort
        self._prev_action = action.copy()
        info = {
            "is_success": success,
            "body_collision": body_col,
            "grip_toggled": grip_toggled,
            "grip_toggles": self._grip_toggles,
        }
        return self.make_obs(), reward, terminated, truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.render_height, width=self.render_width)
        self._renderer.update_scene(self.data, camera=self.camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
