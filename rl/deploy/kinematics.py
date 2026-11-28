"""Kinematics engine for deployment — uses MuJoCo as a pure FK/jacobian calculator.

WHY: the training env's IK uses this exact math on this exact model. Running the
SAME computation on the real robot guarantees that the policy's EE-delta commands
are interpreted identically in sim and reality. MuJoCo is a lightweight pip
package (no rendering needed here — mj_forward/mj_jacSite are pure math).

The scene.xml (or arm-only variant) must match the real robot's URDF — which is
the whole point of the measurement/auto-sim-construction pipeline.

Usage:
    kin = Kinematics("scene.xml")
    kin.set_joint_positions([j1..j6])       # from real encoders
    ee_pos, ee_quat = kin.ee_pose()
    dq = kin.ik_step_towards(target_pos)    # one damped-least-squares iteration (np array, 6)
"""
import numpy as np


class Kinematics:
    def __init__(self, scene_xml_path, ee_site_name="ee_site",
                 arm_joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
                 ik_damping=1e-2):
        import mujoco
        self.model = mujoco.MjModel.from_xml_path(scene_xml_path)
        self.data = mujoco.MjData(self.model)
        self.mujoco = mujoco
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)
        assert self.ee_site_id >= 0, "ee site not found: " + ee_site_name
        # resolve joint qpos/dof addresses in model order
        self.arm_qpos = []
        self.arm_dof = []
        for jn in arm_joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            assert jid >= 0, "joint not found: " + jn
            self.arm_qpos.append(int(self.model.jnt_qposadr[jid]))
            self.arm_dof.append(int(self.model.jnt_dofadr[jid]))
        self.ik_damping = ik_damping

    def set_joint_positions(self, q):
        for adr, v in zip(self.arm_qpos, q):
            self.data.qpos[adr] = v
        for adr in self.arm_dof:
            self.data.qvel[adr] = 0.0
        self.mujoco.mj_forward(self.model, self.data)

    def ee_pose(self):
        """returns (pos, quat xyzw) of the ee site in world/base frame."""
        pos = self.data.site_xpos[self.ee_site_id].copy()
        rot = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
        quat = np.zeros(4)
        self.mujoco.mju_mat2Quat(quat, rot.flatten())
        # mujoco quat is wxyz — convert to xyzw to match env convention
        return pos, np.array([quat[1], quat[2], quat[3], quat[0]])

    def jacobian_pos(self):
        """3x6 position jacobian of ee site wrt arm joints (in arm joint order)."""
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        self.mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)
        return jacp[:, self.arm_dof]

    def ik_step_towards(self, target_pos, step_gain=1.0):
        """One damped-least-squares position-only IK iteration.
        Returns joint increment dq (6,) moving ee toward target_pos.
        NOTE: mirrors the training env exactly — position-only, rotation free."""
        ee_pos, _ = self.ee_pose()
        err = np.asarray(target_pos) - ee_pos
        J = self.jacobian_pos()
        lam = self.ik_damping
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), err)
        return dq * step_gain

    def solve_positions(self, start_q, target_pos, iters=50, tol=1e-4):
        """Multi-iteration DLS solve → joint positions reaching target_pos.
        Returns (q_solution(6,), final_err_norm). Used OFFLINE for pre-positioning,
        NOT in the 20Hz loop (there single steps suffice — closed loop corrects)."""
        q = np.asarray(start_q, dtype=np.float64).copy()
        for _ in range(iters):
            self.set_joint_positions(q)
            ee_pos, _ = self.ee_pose()
            err = np.asarray(target_pos) - ee_pos
            if np.linalg.norm(err) < tol:
                break
            dq = self.ik_step_towards(target_pos)
            q = q + dq
        self.set_joint_positions(q)
        ee_pos, _ = self.ee_pose()
        return q, float(np.linalg.norm(np.asarray(target_pos) - ee_pos))
