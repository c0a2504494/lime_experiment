"""Observation builder — constructs the EXACT obs layout the policy was trained on.

Layout (order matters, do not reorder!):
    qpos_arm(6) qpos_grip(2) qvel_arm(6) qvel_grip(2)
    ee_pos(3) ee_quat_xyzw(4)
    cubeA: pos(3) quat_xyzw(4) linvel(3) angvel(3)   ← 13 dims
    cubeB: pos(3) quat_xyzw(4) linvel(3) angvel(3)   ← 13 dims
    cubeA_pos - ee_pos (3)
    cubeB_pos - cubeA_pos (3)
    = 6+2+6+2+3+4+13+13+3+3 = 55 dims  (verify against env at first run!)

The obs dict for HER policies:
    observation: the 55-dim vector above
    achieved_goal: cube A TRUE position (3) — for deployment, the best estimate
    desired_goal: from policy_runner.make_goal()

REAL-ROBOT DATA SOURCES (the adaptation layer — calibrate per robot):
    qpos/qvel: Dynamixel present_position/present_velocity (rad, rad/s)
    ee_pos/quat: forward kinematics via Kinematics (NEVER direct measurement)
    cube pos: perception module (HSV/depth) in BASE frame — the critical input
    cube quat: unknown on real robot v1 → use identity (0,0,0,1). The policy saw
        noisy-but-true quats in training; v1 hypothesis: cubes rest face-aligned
        so identity is close. Validate in noise-injection test before deployment.
    cube velocities: finite-difference of perception positions (lp-filtered),
        or zeros as fallback. DECISION PENDING (see AGENTS.md) — default diff-estimate.
"""
import numpy as np


class ObsBuilder:
    def __init__(self, vel_alpha=0.5):
        self.prev_ca = None
        self.prev_cb = None
        self.prev_time = None
        self.vel_alpha = vel_alpha  # low-pass on velocity estimates

    def reset_episode(self):
        self.prev_ca = None
        self.prev_cb = None
        self.prev_time = None

    def build(self, qpos_arm, qpos_grip, qvel_arm, qvel_grip,
              ee_pos, ee_quat, ca_pos, cb_pos,
              ca_quat=None, cb_quat=None, ca_vel=None, cb_vel=None,
              ca_angvel=None, cb_angvel=None, desired_goal=None, time_now=None):
        """All inputs in base frame, SI units. quats in xyzw.
        If velocities are None, finite-difference estimation is used."""
        ca_quat = np.array([0, 0, 0, 1.0]) if ca_quat is None else np.asarray(ca_quat)
        cb_quat = np.array([0, 0, 0, 1.0]) if cb_quat is None else np.asarray(cb_quat)
        ca_pos = np.asarray(ca_pos, dtype=np.float64)
        cb_pos = np.asarray(cb_pos, dtype=np.float64)
        ee_pos = np.asarray(ee_pos, dtype=np.float64)

        if ca_vel is None or cb_vel is None:
            ca_vel, cb_vel = self._estimate_velocities(ca_pos, cb_pos, time_now)
        ca_angvel = np.zeros(3) if ca_angvel is None else np.asarray(ca_angvel)
        cb_angvel = np.zeros(3) if cb_angvel is None else np.asarray(cb_angvel)

        obs = np.concatenate([
            np.asarray(qpos_arm), np.asarray(qpos_grip),
            np.asarray(qvel_arm), np.asarray(qvel_grip),
            ee_pos, np.asarray(ee_quat),
            ca_pos, ca_quat, np.asarray(ca_vel), ca_angvel,
            cb_pos, cb_quat, np.asarray(cb_vel), cb_angvel,
            ca_pos - ee_pos,
            cb_pos - ca_pos,
        ])
        return {
            "observation": obs.astype(np.float64),
            "achieved_goal": ca_pos.copy(),
            "desired_goal": np.asarray(desired_goal, dtype=np.float64),
        }

    def _estimate_velocities(self, ca_pos, cb_pos, time_now):
        if self.prev_ca is None or time_now is None or self.prev_time is None:
            self.prev_ca, self.prev_cb, self.prev_time = ca_pos.copy(), cb_pos.copy(), time_now
            return np.zeros(3), np.zeros(3)
        dt = max(time_now - self.prev_time, 1e-3)
        va = self.vel_alpha * (ca_pos - self.prev_ca) / dt + (1 - self.vel_alpha) * 0.0
        vb = self.vel_alpha * (cb_pos - self.prev_cb) / dt + (1 - self.vel_alpha) * 0.0
        self.prev_ca, self.prev_cb, self.prev_time = ca_pos.copy(), cb_pos.copy(), time_now
        return va, vb
