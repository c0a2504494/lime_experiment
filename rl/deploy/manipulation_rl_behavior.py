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
