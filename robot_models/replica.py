"""Build the two-axis robot with configurable geometry, inertia and gearing."""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from robot_models import ARM_XML


def resolve_xml_path(config=None):
    """Resolve the selected template relative to the repository root."""
    source = (config or {}).get('sources', {}).get('geometry', {}).get('file')
    path = ARM_XML.parent.parent / source if source else ARM_XML
    if not path.is_file():
        raise ValueError(f'Robot XML not found: {path}')
    return path


def build_model(config):
    """Build the detailed replica or the delay benchmark's two-axis XML."""
    home = np.asarray(config['home_joint_deg'], dtype=float)
    if home.shape != (2,) or not np.all(np.isfinite(home)):
        raise ValueError('home_joint_deg must contain two finite angles')
    path = resolve_xml_path(config)
    root = ET.parse(path).getroot()
    if 'geometry' in config:
        _configure_assembly(root, config)
    elif path == ARM_XML:
        raise ValueError('The replica requires geometry parameters')

    joints = {j.get('name'): j for j in root.findall('.//worldbody//joint')}
    if len(joints) != 2 or {a['joint'] for a in config['axes']} != set(joints):
        raise ValueError('The two active joints must match the selected XML')
    root.find('option').set('timestep', str(config['physics_timestep_s']))
    # The viewer draws the moving target from the current joint command.
    for geom in root.findall(".//body[@name='target']/geom"):
        geom.set('rgba', '0 0 0 0')
    actuators = root.find('actuator')
    actuators.clear()
    default_armature = root.find('default/joint').get('armature', '0')
    for i, axis in enumerate(config['axes']):
        name = axis['joint']
        ratio = axis['motor_sign'] * axis['gear_ratio']
        limit = axis['motor_torque_limit_Nm']
        ET.SubElement(actuators, 'motor', name=f'replica_motor_{i}', joint=name,
                      gear=str(ratio), ctrllimited='true', ctrlrange=f'{-limit} {limit}')
        joint = joints[name]
        armature = float(joint.get('armature', default_armature))
        joint.set('armature', str(armature + axis['rotor_inertia_kg_m2'] * ratio**2))
    xml = ET.tostring(root, encoding='unicode')
    model = mujoco.MjModel.from_xml_string(xml)
    for axis, angle in zip(config['axes'], np.deg2rad(home)):
        j = model.joint(axis['joint']).id
        if model.jnt_limited[j] and not model.jnt_range[j, 0] <= angle <= model.jnt_range[j, 1]:
            raise ValueError(f"Home angle outside joint limits: {axis['joint']}")
    return model, xml


def _configure_assembly(root, config):
    """Retain the filmed assembly's structure while parameterizing measured links.

    Visual pieces are massless and non-colliding. The two explicit moving-group
    inertials carry the supplied masses; their distribution is a rod approximation.
    Only coarse link collision shapes interact with the environment.
    """
    g = config['geometry']
    if g.get('type') != 'video_assembly' or g['layout'] != 'yaw_pitch':
        raise ValueError('Video assembly supports two active yaw/pitch axes only')
    if [a['joint'] for a in config['axes']] != ['j1_base_yaw','j2_shoulder']:
        raise ValueError('Video assembly uses base yaw and the elevated arm hinge, labeled j2_shoulder for API compatibility')
    if not np.array_equal(config['axes'][1]['gyro_axis_local'],[0,-1,0]):
        raise ValueError('Arm gyro axis must match the assumed pitch layout')
    for k in ['base_length_m','arm_length_m','base_mass_kg','arm_mass_kg',
              'base_radius_m','arm_radius_m','mount_height_m']:
        if not np.isfinite(g[k]) or g[k] <= 0:
            raise ValueError(f'Geometry {k} must be positive and finite')
    for k in ['lower_inclination_deg','nominal_arm_pitch_deg']:
        if not np.isfinite(g[k]): raise ValueError(f'Invalid angle: {k}')
    tool = np.asarray(g['tool_offset_m'],dtype=float)
    if tool.shape != (3,) or not np.all(np.isfinite(tool)):
        raise ValueError('tool_offset_m must be a finite 3-vector')
    base=root.find(".//body[@name='base_yaw']")
    arm=root.find(".//body[@name='shoulder']")
    base.set('pos',f"0 0 {g['mount_height_m']}")
    theta=np.deg2rad(g['lower_inclination_deg'])
    end=np.array([-np.sin(theta),0,np.cos(theta)])*g['base_length_m']
    old=np.deg2rad(25);delta=old-theta
    rotation=np.array([[np.cos(delta),0,np.sin(delta)],[0,1,0],[-np.sin(delta),0,np.cos(delta)]])
    scale=g['base_length_m']/.125
    for geom in base.findall('geom'):
        if 'fromto' in geom.attrib:
            points=np.fromstring(geom.get('fromto'),sep=' ').reshape(2,3)
            points[:,[0,2]] *= scale
            geom.set('fromto',' '.join(map(str,(points@rotation.T).ravel())))
        elif 'pos' in geom.attrib:
            pos=np.fromstring(geom.get('pos'),sep=' ');pos[[0,2]]*=scale
            geom.set('pos',' '.join(map(str,rotation@pos)))
    arm.set('pos',' '.join(map(str,end)))
    arm.set('euler',f"0 {-np.deg2rad(g['nominal_arm_pitch_deg'])} 0")
    # Extend the boom; the distal assembly stays attached to its endpoint.
    scale=g['arm_length_m']/.220
    for geom in arm.findall('geom'):
        if 'fromto' in geom.attrib:
            points=np.fromstring(geom.get('fromto'),sep=' ').reshape(2,3)
            points[:,0]*=scale
            geom.set('fromto',' '.join(map(str,points.ravel())))
        elif 'pos' in geom.attrib:
            pos=np.fromstring(geom.get('pos'),sep=' ');pos[0]*=scale
            geom.set('pos',' '.join(map(str,pos)))
    root.find(".//geom[@name='lower_collision']").set('size',str(g['base_radius_m']))
    root.find(".//geom[@name='upper_collision']").set('size',str(g['arm_radius_m']))
    # Body inertias use measured masses and explicit estimated distributions.
    inertial=base.find('inertial');mass=g['base_mass_kg'];length=g['base_length_m'];radius=g['base_radius_m']
    parallel=.5*mass*radius**2;perpendicular=mass*(length**2+3*radius**2)/12
    unit=end/length;tensor=perpendicular*np.eye(3)+(parallel-perpendicular)*np.outer(unit,unit)
    inertial.attrib.pop('diaginertia',None)
    inertial.set('mass',str(mass));inertial.set('pos',' '.join(map(str,end/2)))
    inertial.set('fullinertia',' '.join(map(str,[tensor[0,0],tensor[1,1],tensor[2,2],tensor[0,1],tensor[0,2],tensor[1,2]])))
    inertial=arm.find('inertial');mass=g['arm_mass_kg'];length=g['arm_length_m'];radius=g['arm_radius_m']
    inertial.set('mass',str(mass));inertial.set('pos',f'{length/2} 0 0')
    inertial.set('diaginertia',f'{.5*mass*radius**2} {mass*(length**2+3*radius**2)/12} {mass*(length**2+3*radius**2)/12}')
    # Tool reference is independent of motor command; its offset is video-estimated.
    arm.find("site[@name='tool_tip']").set('pos',' '.join(map(str,np.array([length,0,0])+tool)))
