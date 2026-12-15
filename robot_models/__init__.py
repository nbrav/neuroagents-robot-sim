"""Geometry and checkpoint identity for the two-axis replica."""
import hashlib
import json
from pathlib import Path

ARM_XML = Path(__file__).resolve().with_name('replica.xml')


def plant_signature(config):
    """Include all physics and drive parameters, allowing new trajectories."""
    fields = ('physics_timestep_s', 'home_joint_deg', 'axes', 'servo')
    # The delay benchmark stores geometry in its XML and checks that file separately.
    fields += tuple(k for k in ('geometry', 'inactive_joint_mode') if k in config)
    plant = {key: config[key] for key in fields}
    return hashlib.sha256(json.dumps(plant, sort_keys=True).encode()).hexdigest()
