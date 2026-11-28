# --- RL policy execution -----------------------------------------------
# requires: rl/deploy package on the robot PC (policy_runner, kinematics,
# obs_builder, control_loop) + scene.xml + checkpoint zips + torch/sb3/mujoco
# in a venv. See rl/deploy/README.md for setup.

_rl_state = {}

def _rl_setup(self):
    if "loop" in _rl_state:
        return
    import sys
    sys.path.insert(0, "/path/to/lime_experiment/rl/deploy")  # TODO: install path
    from policy_runner import PolicyRunner
    from kinematics import Kinematics
    from obs_builder import ObsBuilder
    from control_loop import RLControlLoop, SafetyConfig
    _rl_state["kin"] = Kinematics("/path/to/scene.xml")
    _rl_state["obsb"] = ObsBuilder()
    _rl_state["policies"] = {
        "grasp": PolicyRunner("/path/to/ckpt_grasp.zip", task="grasp"),
        "stack": PolicyRunner("/path/to/ckpt_stack.zip", task="stack"),
    }

@actor
def rl_grasp(self, timeout=12.0):
    """Run the RL grasp policy at 20Hz until success/timeout.
    TODO real interfaces — wire these to the existing cm1/ros plumbing:
      read_state: Dynamixel present_position/velocity (already in cm1 somewhere?
                  joint_stat is maintained for move_joint but velocities need reading)
      send_joint_targets: DIRECT Dynamixel position writes at 20Hz — NOT moveit!
      perception: existing cube detection (lib/cube_pose.py / behavior/opencv.py)
                  converted into the ARM BASE frame — frame consistency is critical,
                  training obs were in the arm base frame.
    Success check: use verify_hold (gripper block) — do NOT trust cube z-height
    alone since perception noise can fake it."""
    _rl_setup(self)
    # TODO: implement robot/perception adapters, then:
    #   result = _rl_state["loop"].run_episode(desired_goal, max_ticks=int(timeout*20))
    raise NotImplementedError("wire robot adapters first — see deploy/README.md")

@actor
def rl_stack(self, timeout=15.0):
    """Run the RL stack policy. Precondition: arm at transport pose, cube held."""
    _rl_setup(self)
    raise NotImplementedError("wire robot adapters first — see deploy/README.md")

@actor
def verify_hold(self):
    """Gripper hold verification WITHOUT moving anything:
    1. read gripper joint position: blocked ~+0.003 rad => cube present,
       near full-close (-0.010) => empty
    2. (optional, if XM430 current feedback available) read present current:
       sustained torque above empty-close baseline => gripping something
    TODO: measure both distributions on the real robot (empty vs holding)
    and pick thresholds — this is a Phase-2 measurement task."""
    # TODO: read present gripper joint position via existing dynamixel plumbing
    raise NotImplementedError("measure distributions first — deploy/README.md")
