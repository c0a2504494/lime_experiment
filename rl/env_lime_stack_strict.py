"""Strict-placement variant of the stack task: success requires a GENUINE stable stack.

Motivation (measured 2026-11-29, measure_release.py): the converged lenient-policy
never even opens the gripper in 7/10 successes — positional alignment while HOLDING
the cube satisfied the old criterion. Forced release afterwards: 0/10 cubes stayed.

Strict success = ALL of:
  1. position: xy < success_xy_tol AND zdiff within success_z_tol of one cube height
     (unchanged loose tolerances — physics does the real selection, see below)
  2. gripper open: both gripper joints above grip_open_thresh
  3. no contact between cube A and the pads (nothing may support the cube)
  4. cube A linear velocity < vel_lin_thresh AND angular velocity < vel_ang_thresh
     (excludes mid-drop/mid-bounce transient pass-throughs: 5mm of fall already
     means 0.31 m/s, 15x above threshold; a resting cube measures ~0.000)
  5. upright: cube z-axis world-z component > upright_thresh (0.9 ~ within 25 deg;
     yaw rotation unaffected, correct for a 90-deg-symmetric cube)

Why loose position tolerances are fine: any off-center/tilted/unstable placement
topples PHYSICALLY, and toppling violates position/velocity/upright within a few
steps — so only genuinely stable centered placements can ever satisfy all five.
The criteria shape the BEHAVIOR (descend fully, release gently, don't drag), not
just the final geometry.

HER note: compute_reward stays position-only (relabeled virtual transitions cannot
know gripper/velocity state — documented, accepted inconsistency). Real rewards
come from step() which uses the strict check.
"""
import numpy as np
import mujoco

from env_lime_stack import LimeStackEnv


class LimeStackStrictEnv(LimeStackEnv):
    def __init__(self, scene_xml_path,
                 grip_open_thresh=0.010,
                 vel_lin_thresh=0.02,
                 vel_ang_thresh=0.5,
                 upright_thresh=0.9,
                 **kw):
        super().__init__(scene_xml_path, **kw)
        self.grip_open_thresh = grip_open_thresh
        self.vel_lin_thresh = vel_lin_thresh
        self.vel_ang_thresh = vel_ang_thresh
        self.upright_thresh = upright_thresh
        self._g_cubea = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_a_geom")
        self._g_pads = frozenset([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pad_l"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pad_r"),
        ])

    def _pads_touching_cube_a(self):
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = (c.geom1, c.geom2)
            if self._g_cubea in pair and (pair[0] in self._g_pads or pair[1] in self._g_pads):
                return True
        return False

    def strict_status(self):
        """Diagnostic breakdown — returns dict of each criterion's pass/fail + values."""
        ca = self._cube_state(self.cube_a_qpos, self.cube_a_dof)
        cb = self._cube_state(self.cube_b_qpos, self.cube_b_dof)
        xy = float(np.linalg.norm(ca[0][:2] - cb[0][:2]))
        zdiff = float(ca[0][2] - cb[0][2])
        pos_ok = bool(xy < self.success_xy_tol and abs(zdiff - self.cube_size) < self.success_z_tol)
        grip_open = bool(np.all(self.data.qpos[self.grip_qpos_adr] > self.grip_open_thresh))
        touching = self._pads_touching_cube_a()
        linvel = float(np.linalg.norm(ca[2]))
        angvel = float(np.linalg.norm(ca[3]))
        vel_ok = bool(linvel < self.vel_lin_thresh and angvel < self.vel_ang_thresh)
        # face-alignment uprightness (correct for a CUBE): any face flat down is stable.
        # a cube rotated exactly 90 deg rests perfectly fine — the z-axis metric wrongly
        # rejects that. metric = max over the 3 cube axes of |axis . worldz| (1.0 = some
        # face exactly horizontal). qw..qz in mujoco wxyz order.
        qw, qx, qy, qz = ca[1]
        r = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
        ])
        up = float(max(abs(r[2, 0]), abs(r[2, 1]), abs(r[2, 2])))
        up_ok = bool(up > self.upright_thresh)
        return dict(pos_ok=pos_ok, grip_open=grip_open, no_contact=not touching,
                    vel_ok=vel_ok, up_ok=up_ok, xy=xy, zdiff=zdiff, linvel=linvel,
                    angvel=angvel, up=up,
                    all_ok=bool(pos_ok and grip_open and not touching and vel_ok and up_ok))

    def _is_success(self):
        return self.strict_status()["all_ok"]
