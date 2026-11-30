"""Build the MuJoCo scene: fixed-base SARA arm + table + 2 cubes + actuators + cameras.

Input:  /content/work/sara_arm.urdf  (or pass urdf_path)
Output: mujoco.MjSpec; compile() and to_xml() are left to the caller.
"""
import mujoco
import numpy as np


def _lookat(pos, target, up=(0, 0, 1)):
    pos = np.array(pos, dtype=float)
    target = np.array(target, dtype=float)
    z = pos - target
    z = z / np.linalg.norm(z)
    x = np.cross(np.array(up, dtype=float), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return list(x) + list(y)


def build_scene(cube_size=0.057, cube_mass=0.09, friction_slide=0.5,
                urdf_path="/content/work/sara_arm.urdf",
                real_lime=False, table_z=0.0, meshes_dir=None):
    spec = mujoco.MjSpec.from_file(urdf_path)
    spec.option.timestep = 0.002
    half = cube_size / 2.0
    wb = spec.worldbody

    if real_lime:
        # Real TurtleBot3 Lime geometry in link1 (arm base) frame:
        # URDF base_link -> link1 is (-0.036, 0, +0.070), so base_link sits at (+0.036, 0, -0.070).
        # table_z defaults to -0.12 (12cm below arm base per user measurement).
        tz = table_z if table_z != 0.0 else -0.12
        wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1],
                    pos=[0.15, 0, tz - 0.021], rgba=[0.25, 0.25, 0.28, 1])
        wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.6, 0.6, 0.01],
                    pos=[0.15, 0, tz - 0.010], rgba=[0.7, 0.55, 0.35, 1])

        # Collision primitives matching URDF (turtlebot3_bigwheel_orin.urdf.xacro)
        # Chassis box: base_link (-0.065, 0, 0.0225) size (0.266, 0.266, 0.095) -> link1 (-0.029, 0, -0.0475)
        wb.add_geom(name="chassis_col", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.133, 0.133, 0.0475], pos=[-0.029, 0.0, -0.0475],
                    rgba=[0.22, 0.25, 0.30, 0.92])
        # LiDAR cylinder: base_link (0.027, 0, 0.10045 - 0.0111) -> link1 (0.063, 0.0, 0.01935)
        wb.add_geom(name="lidar_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    size=[0.025, 0.0189, 0.0], pos=[0.063, 0.0, 0.01935],
                    rgba=[0.10, 0.10, 0.12, 1.0])
        # RealSense D435 on front of chassis: base_link (0.04855, -0.0175, -0.0142) -> link1 (0.08455, -0.0175, -0.0842)
        wb.add_geom(name="realsense_col", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.0125, 0.045, 0.0125], pos=[0.08455, -0.0175, -0.0842],
                    rgba=[0.78, 0.82, 0.88, 1.0])
        # Left/right wheels: base_link (0, +-0.147125, 0) -> link1 (0.036, +-0.147125, -0.070), r=0.06, len=0.02425
        for side, sy in [("wheel_l_col", 0.147125), ("wheel_r_col", -0.147125)]:
            wb.add_geom(name=side, type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        size=[0.06, 0.012125, 0.0], pos=[0.036, sy, -0.070],
                        quat=[0.7071068, 0.7071068, 0.0, 0.0],
                        rgba=[0.12, 0.12, 0.14, 1.0])

        wb.add_light(name="toplight", pos=[0.3, -0.2, 1.0], dir=[-0.2, 0.1, -1],
                     diffuse=[0.85, 0.85, 0.85])
        wb.add_light(name="filllight", pos=[0.5, -0.6, 0.4], dir=[-0.4, 0.5, -0.3],
                     diffuse=[0.35, 0.35, 0.35])
        wb.add_camera(name="overview", pos=[0.56, -0.50, 0.34],
                      xyaxes=_lookat([0.56, -0.50, 0.34], [0.06, 0.0, 0.00]), fovy=52)
        wb.add_camera(name="side", pos=[0.08, -0.74, 0.06],
                      xyaxes=_lookat([0.08, -0.74, 0.06], [0.08, 0.0, 0.04]), fovy=48)
        wb.add_camera(name="front", pos=[0.58, 0.0, 0.12],
                      xyaxes=_lookat([0.58, 0.0, 0.12], [0.08, 0.0, -0.03]), fovy=50)
        wb.add_camera(name="top", pos=[0.12, 0.001, 0.72],
                      xyaxes=_lookat([0.12, 0.001, 0.72], [0.12, 0.0, 0.0]), fovy=50)
        # Onboard RealSense D435 viewpoint (+x forward, slightly level)
        wb.add_camera(name="realsense", pos=[0.097, -0.0175, -0.0842],
                      xyaxes=_lookat([0.097, -0.0175, -0.0842], [0.35, -0.0175, -0.0842]), fovy=58)
        cube_z0 = tz + half
        cube_spawns = [
            ("cube_a", [0.20, -0.06, cube_z0], [0.9, 0.1, 0.1, 1]),
            ("cube_b", [0.20, 0.06, cube_z0], [0.1, 0.1, 0.9, 1]),
        ]
    else:
        wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1],
                    pos=[0.15, 0, -0.021], rgba=[0.3, 0.3, 0.3, 1])
        wb.add_geom(name="pedestal", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.06, 0.06, 0.005],
                    pos=[0, 0, -0.005], rgba=[0.2, 0.2, 0.2, 1], contype=0, conaffinity=0)
        wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.4, 0.01],
                    pos=[0.15, 0, -0.011], rgba=[0.7, 0.55, 0.35, 1])
        wb.add_light(name="toplight", pos=[0.3, 0, 1.0], dir=[-0.3, 0, -1],
                     diffuse=[0.8, 0.8, 0.8])
        wb.add_camera(name="overview", pos=[0.5, -0.4, 0.4],
                      xyaxes=_lookat([0.5, -0.4, 0.4], [0.12, 0, 0.05]), fovy=55)
        wb.add_camera(name="front", pos=[0.55, 0.0, 0.15],
                      xyaxes=_lookat([0.55, 0.0, 0.15], [0.1, 0, 0.08]), fovy=50)
        wb.add_camera(name="top", pos=[0.15, 0.001, 0.7],
                      xyaxes=_lookat([0.15, 0.001, 0.7], [0.15, 0, 0]), fovy=50)
        cube_spawns = [
            ("cube_a", [0.20, -0.08, half], [0.9, 0.1, 0.1, 1]),
            ("cube_b", [0.20, 0.10, half], [0.1, 0.1, 0.9, 1]),
        ]

    friction = [friction_slide, 0.005, 0.0001]
    for name, pos, col in cube_spawns:
        body = wb.add_body(name=name, pos=pos)
        body.add_freejoint(name=name + "_free")
        body.add_geom(name=name + "_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[half, half, half], mass=cube_mass, friction=friction, rgba=col)
        body.add_site(name=name + "_center", pos=[0, 0, 0], size=[0.005])

    for b in spec.bodies:
        if b.name == "end_effector_link":
            b.add_site(name="ee_site", pos=[0, 0, 0], size=[0.005], rgba=[1, 1, 0, 1])

    jr = {
        "joint1": (-2.827, 2.827),
        "joint2": (-1.698, 1.766),
        "joint3": (-1.759, 1.856),
        "joint4": (-1.571, 1.571),
        "joint5": (-1.668, 1.781),
        "joint6": (-2.827, 2.827),
    }
    for jname, (lo, hi) in jr.items():
        act = spec.add_actuator(name=jname + "_pos", target=jname)
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        # validated servo params (session 3-4): kp400 kv40 forcerange +-8.
        # stock kp100 was too weak: gravity steady-state error ~1cm, cannot lift with load.
        act.gainprm[0] = 400.0
        act.biasprm[1] = -400.0
        act.biasprm[2] = -40.0
        act.ctrlrange = [lo, hi]
        act.forcerange = [-8.0, 8.0]

    act = spec.add_actuator(name="gripper_pos", target="gripper_left_joint")
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    # validated gripper servo: kp1500 kv15 forcerange +-4.
    # stock kp50/+-1 gives <1N pinch force — cube slips out no matter the friction.
    act.gainprm[0] = 1500.0
    act.biasprm[1] = -1500.0
    act.biasprm[2] = -15.0
    act.ctrlrange = [-0.010, 0.019]
    act.forcerange = [-4.0, 4.0]

    return spec


if __name__ == "__main__":
    import argparse, os, re, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-lime", action="store_true")
    ap.add_argument("--table-z", type=float, default=-0.12)
    ap.add_argument("--urdf", type=str, default="/content/work/sara_arm.urdf")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    spec = build_scene(urdf_path=args.urdf, real_lime=args.real_lime, table_z=args.table_z if args.real_lime else 0.0)
    model = spec.compile()
    print("scene compile OK nq:", model.nq, "nu:", model.nu)
    xml = spec.to_xml()
    # Exclude world-geom contact vs the arm base link: the link2 mesh dips 4.4mm
    # into the table geom at zero pose and the contact friction completely locks
    # joint1 rotation (phantom constraint forces cancel the actuator torque).
    if "<contact>" not in xml:
        block = ('  <contact>\n'
                 '    <exclude body1="world" body2="link2"/>\n'
                 '  </contact>\n')
        xml = xml.replace("</mujoco>", block + "</mujoco>")
    # joint friction/damping: URDF ships frictionloss 1.0Nm / damping 0.7 which makes
    # position servos unable to move the arm at all. Overwrite on arm+gripper joints only.
    def _fix_joint(m):
        attrs = m.group(0)
        attrs = re.sub(r'frictionloss="[^"]*"', 'frictionloss="0.02"', attrs)
        attrs = re.sub(r'damping="[^"]*"', 'damping="0.1"', attrs)
        if 'frictionloss' not in attrs:
            attrs = attrs[:-2] + ' frictionloss="0.02" damping="0.1"/>'
        return attrs
    for jn in ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6",
               "gripper_left_joint", "gripper_right_joint"]:
        xml = re.sub(r'<joint[^>]*name="' + jn + r'"[^>]*/>', _fix_joint, xml)
    out_final = args.out or ("/content/work/scene_lime_real.xml" if args.real_lime else "/content/work/scene.xml")
    out_raw = out_final.replace(".xml", "_raw.xml")
    with open(out_raw, "w", encoding="utf-8") as f:
        f.write(xml)
    # pads + contact stiffening + equality stiffening (all required for friction
    # grasping — see make_pad_scene.py and AGENTS.md session 3-4 findings).
    # scene.xml IS the final training scene.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_pad_scene import make_pad_scene
    make_pad_scene(out_raw, out_final)
    print(f"{out_final} written (with pads + stiffening)")
