"""Pure motor-coordinate PD, with no integral, inverse dynamics or gravity term."""
import numpy as np


def pd_torque(reference, position, velocity, kp, kd):
    # D acts on measured velocity to avoid derivative kick at notebook setpoint jumps.
    return kp*(reference-position)-kd*velocity


def advance_profile(position, velocity, target, max_speed, max_acceleration, dt):
    """Online bounded reference, an approximation of run_target motion shaping."""
    error = target-position
    desired_v = np.sign(error)*np.minimum(max_speed, np.sqrt(2*max_acceleration*np.abs(error)))
    next_v = velocity+np.clip(desired_v-velocity, -max_acceleration*dt, max_acceleration*dt)
    next_p = position+next_v*dt
    arrived = (error*(target-next_p) <= 0) & (np.abs(error) < np.abs(next_v*dt)+1e-12)
    return np.where(arrived, target, next_p), np.where(arrived, 0., next_v)
