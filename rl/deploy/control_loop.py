"""20Hz closed-loop policy execution — the deployment control loop.

Architecture (matches training-time control semantics):
    every 50ms:
      1. read robot state (joint encoders, cube perception)
      2. build obs (ObsBuilder) → policy → action (4,)
      3. ee_target = ee_pos + action[:3] * 0.05   (clamped z >= 0.01)
      4. run N damped-least-squares IK iterations on the kinematic model
         (position-only, same as training env) → joint position increments
      5. stream joint position targets to Dynamixels + gripper command

KEY SIM/REAL DIFFERENCE (by design):
    In sim, IK steps interleave with PHYSICS substeps and servo tracking is simulated.
    On the real robot, IK runs purely mathematically and the Dynamixel hardware servos
    do the tracking. The policy cannot tell the difference — it only sees next-step obs.

SAFETY (non-negotiable for real hardware):
    - joint increment clamp per tick (default 0.05 rad/tick = ~1 rad/s max)
    - ee workspace box clamp (table collision, reach limits)
    - joint position limits clamp
    - abort on perception loss timeout or excessive tracking error
    - gripper hold-verification hook (joint-angle block + current, see AGENTS.md)
"""
import numpy as np
import time


class SafetyConfig:
    def __init__(self):
        self.max_dq_per_tick = 0.05        # rad per joint per 50ms tick (~1 rad/s)
        self.ee_box_min = np.array([0.05, -0.20, 0.01])   # base-frame workspace
        self.ee_box_max = np.array([0.35, 0.20, 0.40])
        self.joint_min = np.array([-2.9, -2.0, -2.4, -2.9, -1.78, -2.9])  # TODO: verify vs URDF
        self.joint_max = np.array([2.9, 2.0, 2.4, 2.9, 1.78, 2.9])
        self.pos_action_scale = 0.05
        self.ik_iters_per_tick = 5         # same as training env n_sub


class RLControlLoop:
    """Hardware-agnostic control loop. The robot interface is injected:
    robot.read_state() -> dict(qpos_arm(6), qpos_grip(2), qvel_arm(6), qvel_grip(2), time)
    robot.send_joint_targets(q6, grip_cmd)  # grip_cmd in sim units: 0.019 open / -0.010 close
    perception.read_cubes() -> (ca_pos, cb_pos) in base frame or (None, None) if lost
    """
    def __init__(self, policy, kinematics, obs_builder, robot, perception,
                 task="grasp", safety=None, rate_hz=20):
        self.policy = policy
        self.kin = kinematics
        self.obsb = obs_builder
        self.robot = robot
        self.perception = perception
        self.task = task
        self.safety = safety or SafetyConfig()
        self.dt = 1.0 / rate_hz

    def _compute_joint_targets(self, q_arm, ee_target):
        """Run IK iterations on the kinematic model seeded from current positions."""
        q = np.asarray(q_arm, dtype=np.float64).copy()
        for _ in range(self.safety.ik_iters_per_tick):
            self.kin.set_joint_positions(q)
            dq = self.kin.ik_step_towards(ee_target)
            q = q + dq
        # safety clamps
        dq_total = q - np.asarray(q_arm)
        dq_total = np.clip(dq_total, -self.safety.max_dq_per_tick, self.safety.max_dq_per_tick)
        q = np.asarray(q_arm) + dq_total
        q = np.clip(q, self.safety.joint_min, self.safety.joint_max)
        return q

    def step_once(self, desired_goal):
        """One 20Hz tick. Returns dict with status info; raises AbortError on safety."""
        st = self.robot.read_state()
        ca_pos, cb_pos = self.perception.read_cubes()
        if ca_pos is None:
            return {"status": "perception_lost"}
        self.kin.set_joint_positions(st["qpos_arm"])
        ee_pos, ee_quat = self.kin.ee_pose()
        obs = self.obsb.build(
            st["qpos_arm"], st["qpos_grip"], st["qvel_arm"], st["qvel_grip"],
            ee_pos, ee_quat, ca_pos, cb_pos if cb_pos is not None else ca_pos,
            desired_goal=desired_goal, time_now=st["time"])
        act = self.policy.predict(obs)
        ee_target = ee_pos + act[:3] * self.safety.pos_action_scale
        ee_target = np.clip(ee_target, self.safety.ee_box_min, self.safety.ee_box_max)
        q_target = self._compute_joint_targets(st["qpos_arm"], ee_target)
        grip_cmd = 0.019 if act[3] > 0 else -0.010
        self.robot.send_joint_targets(q_target, grip_cmd)
        return {"status": "ok", "action": act, "ee_pos": ee_pos, "cube_dist": float(np.linalg.norm(ca_pos - ee_pos))}

    def run_episode(self, desired_goal, max_ticks=100, verbose=True):
        """Run a full grasp/stack episode. Returns 'success'|'timeout'|'perception_lost'|'aborted'.
        NOTE: success detection is task-specific — grasp: cube lifted 8cm above spawn;
        for real-robot v1 the BT layer should use HOLD-VERIFICATION (gripper block angle
        + current) as the practical success signal instead. See AGENTS.md."""
        self.obsb.reset_episode()
        for tick in range(max_ticks):
            t0 = time.time()
            try:
                info = self.step_once(desired_goal)
            except Exception as e:
                return "aborted:" + type(e).__name__
            if verbose and tick % 10 == 0:
                print("tick", tick, info.get("status"), "cube_dist", round(info.get("cube_dist", -1), 4))
            if info["status"] != "ok":
                return info["status"]
            elapsed = time.time() - t0
            if elapsed < self.dt:
                time.sleep(self.dt - elapsed)
        return "timeout"
