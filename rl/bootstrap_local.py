"""Local (Windows) variant of bootstrap_colab.py — builds scene.xml from the
external/turtlebot3_lime checkout next to this repo. Pure python, no ROS needed.

Output: rl/render_local/sara_arm.urdf, rl/render_local/scene.xml
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "render_local")
REPO = os.path.normpath(os.path.join(HERE, "..", "external", "turtlebot3_lime"))
DESC = os.path.join(REPO, "turtlebot3_lime_description").replace("\\", "/")


def expand_xacro():
    os.makedirs(WORK, exist_ok=True)
    src_path = os.path.join(DESC, "urdf", "open_manipulator_sara.urdf.xacro")
    with open(src_path, encoding="utf-8") as f:
        macro = f.read()

    wrapper = (
        '<?xml version="1.0"?>\n'
        '<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="sara_arm">\n'
        + re.search(r"<robot[^>]*>(.*)</robot>", macro, re.S).group(1)
        + '\n  <xacro:open_manipulator_sara prefix=""/>\n'
        "</robot>\n"
    )
    wrapper_path = os.path.join(WORK, "sara_wrapper.xacro")
    with open(wrapper_path, "w", encoding="utf-8") as f:
        f.write(wrapper)

    import xacro
    doc = xacro.process_file(wrapper_path)
    urdf = doc.toprettyxml(indent="  ")
    urdf = urdf.replace("package://turtlebot3_lime_description", DESC)

    link6 = re.search(r'<link name="link6">.*?</link>', urdf, re.S)
    assert link6, "link6 not found"
    block = link6.group(0)
    inertials = list(re.finditer(r"<inertial>.*?</inertial>", block, re.S))
    if len(inertials) > 1:
        placeholder = next(i for i in inertials if "0.033" in i.group(0))
        urdf = urdf.replace(block, block.replace(placeholder.group(0), ""))
        print("duplicate inertial removed")

    out = os.path.join(WORK, "sara_arm.urdf")
    with open(out, "w", encoding="utf-8") as f:
        f.write(urdf)
    print("urdf written:", out)
    return out


def build(urdf_path):
    sys.path.insert(0, HERE)
    from build_scene import build_scene
    spec = build_scene(urdf_path=urdf_path)
    model = spec.compile()
    print("scene compile OK nq:", model.nq, "nu:", model.nu)
    xml = spec.to_xml()
    if "<contact>" not in xml:
        block = ('  <contact>\n'
                 '    <exclude body1="world" body2="link2"/>\n'
                 '  </contact>\n')
        xml = xml.replace("</mujoco>", block + "</mujoco>")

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
    raw = os.path.join(WORK, "scene_raw.xml")
    with open(raw, "w", encoding="utf-8") as f:
        f.write(xml)

    from make_pad_scene import make_pad_scene
    final = os.path.join(WORK, "scene.xml")
    make_pad_scene(raw, final)
    print("scene.xml written:", final)

    # verification: final scene must compile and contain key fixes
    import mujoco
    m = mujoco.MjModel.from_xml_path(final)
    print("final compile OK nq:", m.nq, "nu:", m.nu)
    txt = open(final, encoding="utf-8").read()
    assert 'pad_l' in txt and 'solimp="0.99 0.999 0.001"' in txt, "pad/stiffening missing!"
    assert 'exclude body1="world" body2="link2"' in xml or '<exclude' in txt, "exclude missing!"
    print("VERIFY-PASS")


if __name__ == "__main__":
    urdf = expand_xacro()
    build(urdf)
    print("BOOTSTRAP-DONE")
