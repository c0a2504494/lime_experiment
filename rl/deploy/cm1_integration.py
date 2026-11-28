"""BT integration for cm1 — drop-in additions connecting RL policies to the behavior tree.

ARCHITECTURE RECAP (from cm1 analysis):
  BT xml node → behavior class (behavior/manipulation.py) → ActorBT →
  run_actor_async(type_string, callback, *args) → ManipulatorNetwork.<type>() @actor method

INTEGRATION = 3 pieces:
  1. behavior classes below → append to cm1/behavior/manipulation.py
  2. actor commands rl_grasp/rl_stack → append to cm1/lib/actor/manipulator.py
  3. tree xml snippets → use <RLGrasp/> <RLStack/> in place of the scripted sequences

CRITICAL DESIGN NOTE — control interface mismatch:
  The existing cm1 arm control is MoveIt2 plan-and-execute (one-shot waypoints).
  RL requires STREAMING joint position targets at 20Hz. MoveIt cannot do this —
  the rl_grasp/rl_stack actor commands must write directly to the Dynamixel bus
  (or the ros2_control joint position interface), BYPASSING MoveIt for the duration
  of the episode. This matches hardware reality: Dynamixels ARE position servos,
  and the sim trained against exactly that model. After episode end, control
  returns to the normal MoveIt-based tree nodes.

  HONEST RISK: the sim servos had kp400/kv40 tuning — real Dynamixel position
  control has its own internal PID/compliance. Expect some tracking difference;
  the closed-loop nature of the policy (fresh obs every 50ms) should absorb most
  of it, but this is THE thing to measure first on real hardware.
"""

# ============================================================================
# PIECE 1: behavior classes — append to cm1/behavior/manipulation.py
# ============================================================================
BEHAVIOR_CLASSES = '''
@behavior
class RLGrasp(ActorBT):
    """Grasp the cube with the trained RL policy (replaces ReachObj/Pick/Fit2/Close).
    Preconditions: cube visible to perception, arm in reach, base stationary.
    Returns SUCCESS when hold-verification passes (gripper block angle + current),
    FAILURE on perception loss / timeout / abort."""
    desc = "grasp cube with trained RL policy"

    def __init__(self, name, node, timeout=12.0):
        super().__init__(name, (("rl_grasp", (float(timeout),)),))


@behavior
class RLStack(ActorBT):
    """Stack the held cube onto cube B with the trained RL policy.
    Preconditions: cube held in gripper (verify first!), cube B visible.
    NOTE: trained assuming grasp-pose start — the BT should first move the arm
    to the transport/home pose that matches training init distribution."""
    desc = "stack held cube onto cube B with trained RL policy"

    def __init__(self, name, node, timeout=15.0):
        super().__init__(name, (("rl_stack", (float(timeout),)),))


@behavior
class VerifyHold(ActorBT):
    """Check the gripper actually holds the cube: joint-angle block test
    (closed angle ~+0.003 rad = blocked at cube width, vs ~-0.010 = empty)
    optionally fused with servo current. Cheap, fast, no motion needed."""
    desc = "verify cube is held (joint block + current)"

    def __init__(self, name, node):
        super().__init__(name, "verify_hold")
'''

# ============================================================================
# PIECE 2: actor commands — append to ManipulatorNetwork in
#          cm1/lib/actor/manipulator.py (template — ROS interfaces are TODO)
# ============================================================================
ACTOR_COMMANDS = '''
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
'''

# ============================================================================
# PIECE 3: tree xml — example rewrite of bt_catch using the RL nodes
# ============================================================================
TREE_XML = '''<root>
    <BehaviorTree ID="bt_catch_rl">
    <Sequence name="main">
        <SetDetector name="set_cube_detector" func_name="my_dtcs.d_cube" id="None"/>
        <Watch name="watch_cube"/>
        <GetObjFront name="get_cube_front"/>
        <GoToPose name="move_to_place_loc"/>
        <!-- the whole ReachObj/Pick/Shift/Fit2/Close sequence collapses into one node -->
        <RLGrasp name="rl_grasp" timeout="[12.0]"/>
        <VerifyHold name="verify_hold"/>
        <ArmHome name="home"/>
    </Sequence>
    </BehaviorTree>
</root>
'''

if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    for fname, content in [("manipulation_rl_behavior.py", BEHAVIOR_CLASSES),
                           ("manipulator_rl_actor.py", ACTOR_COMMANDS),
                           ("bt_catch_rl.xml", TREE_XML)]:
        with open(os.path.join(here, fname), "w", encoding="utf-8") as f:
            f.write(content.strip() + "\n")
        print("written:", fname)
