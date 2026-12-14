"""Keep the six-axis geometry; mechanically fix the four inactive joints.

Fixed hinge transforms are baked into body poses, so there are exactly two
physical DOFs and no invisible PD controllers holding the other four axes.
Gearing maps motor torque to output torque and reflects rotor inertia.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from robot_models import ARM_XML

JOINTS = ('j1_base_yaw', 'j2_shoulder', 'j3_elbow', 'j4_arm_roll', 'j5_wrist', 'j6_tool_roll')
ROOT_DIR = Path(__file__).resolve().parents[1]

def resolve_xml_path(config=None):
    """Resolve the geometry XML path from config, falling back to default ARM_XML."""
    if config is not None:
        rel = config.get('sources', {}).get('geometry', {}).get('file')
        if rel:
            candidate = ROOT_DIR / rel
            if candidate.is_file():
                return candidate
    return ARM_XML

def build_model(config):
    xml_path = resolve_xml_path(config)
    nominal = mujoco.MjModel.from_xml_path(str(xml_path))
    tree = ET.parse(xml_path)
    root = tree.getroot()
    home = np.deg2rad(config['home_joint_deg'])
    active = [axis['joint'] for axis in config['axes']]
    model_joints = tuple(nominal.joint(i).name for i in range(nominal.njnt))
    if len(active) != 2 or len(set(active)) != 2 or any(name not in model_joints for name in active):
        raise ValueError('Exactly two distinct known joints must be controlled')
    if not np.all(np.isfinite(home)):
        raise ValueError('home_joint_deg must contain finite angles')
    if len(model_joints) == 6 and model_joints == JOINTS:
        if home.shape != (6,):
            raise ValueError('home_joint_deg must contain six finite angles')
        if config['inactive_joint_mode'] != 'welded_at_home':
            raise ValueError('Only explicit welded_at_home support is currently modeled')
        joint_order = JOINTS
    elif len(model_joints) == 2 and set(active) == set(model_joints):
        if home.shape != (2,):
            raise ValueError('home_joint_deg must contain two finite angles for 2-DOF geometry')
        joint_order = tuple(active)
    else:
        raise ValueError('Unsupported joint layout in geometry XML')
    for name, angle in zip(joint_order, home):
        j = nominal.joint(name)
        if nominal.jnt_limited[j.id] and not nominal.jnt_range[j.id, 0] <= angle <= nominal.jnt_range[j.id, 1]:
            raise ValueError(f'Home angle outside joint limits: {name}')
    if len(joint_order) == 6:
        for body in root.iter('body'):
            for joint in list(body.findall('joint')):
                name = joint.attrib['name']
                if name in active:
                    continue
                j = nominal.joint(name)
                angle = home[JOINTS.index(name)]
                quat = nominal.body_quat[int(nominal.jnt_bodyid[j.id])].copy()
                rotation = np.r_[np.cos(angle/2), nominal.jnt_axis[j.id]*np.sin(angle/2)]
                result = np.empty(4)
                mujoco.mju_mulQuat(result, quat, rotation)
                for key in ('euler', 'axisangle', 'xyaxes', 'zaxis'):
                    body.attrib.pop(key, None)
                body.set('quat', ' '.join(map(str, result)))
                body.remove(joint)
    actuators = root.find('actuator')
    actuators.clear()
    for i, axis in enumerate(config['axes']):
        name = axis['joint']
        ratio = axis['motor_sign']*axis['gear_ratio']
        limit = axis['motor_torque_limit_Nm']
        ET.SubElement(actuators, 'motor', name=f'replica_motor_{i}', joint=name,
                      gear=str(ratio), ctrlrange=f'{-limit} {limit}')
        elem = next(j for j in root.iter('joint') if j.get('name') == name)
        old_armature = float(elem.get('armature', root.find('default/joint').get('armature', '0')))
        elem.set('armature', str(old_armature+axis['rotor_inertia_kg_m2']*ratio**2))
    root.find('option').set('timestep', str(config['physics_timestep_s']))
    # Hide the old Cartesian target; this experiment has angular references.
    target = root.find(".//body[@name='target']")
    if target is not None:
        for geom in target.findall('geom'):
            geom.set('rgba', '0 0 0 0')
    xml = ET.tostring(root, encoding='unicode')
    return mujoco.MjModel.from_xml_string(xml), xml
