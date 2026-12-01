"""Interactive viewer for the replica recording protocol; no control logic."""
import time
import mujoco
import numpy as np


def draw_tool_trace(scene, records):
    """Display actual tool motion without inventing a Cartesian target path."""
    scene.ngeom = 0
    for a, b in zip(records[:-1], records[1:]):
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                           np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                           np.array([.1, .5, .9, 1.], dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .001,
                            np.array(a[22:25]), np.array(b[22:25]))
        scene.ngeom += 1


def run_viewer(experiment):
    from mujoco import viewer as mjviewer
    e = experiment
    with mjviewer.launch_passive(e.m, e.d) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [.15, 0, .25]
            viewer.cam.distance = 1.
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -20
        batch = max(1, round(1/(60*e.m.opt.timestep)))
        while viewer.is_running() and e.count < e.total_steps:
            start = time.perf_counter()
            steps = min(batch, e.total_steps-e.count)
            with viewer.lock():
                for _ in range(steps):
                    e.step()
                draw_tool_trace(viewer.user_scn, e.records)
            viewer.sync()
            time.sleep(max(0, steps*e.m.opt.timestep-(time.perf_counter()-start)))
