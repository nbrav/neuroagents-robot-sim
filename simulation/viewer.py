"""Interactive viewer and target overlays for the replica; no control logic."""
from copy import deepcopy
import time
import mujoco
import numpy as np
from scenarios.replica import ReplicaTrajectory
from simulation.hud import RunHUD


def _polyline(scene, points, color, width=.001):
    for a, b in zip(points[:-1], points[1:]):
        if scene.ngeom >= scene.maxgeom:
            break
        if np.linalg.norm(np.asarray(b)-a) < 1e-10:
            continue
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                           np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                           np.array(color, dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                            np.asarray(a), np.asarray(b))
        scene.ngeom += 1


def draw_tool_trace(scene, records, reset=True):
    """Display actual tool motion; downsample to fit the viewer's geometry budget."""
    if reset:
        scene.ngeom = 0
    capacity = scene.maxgeom-scene.ngeom
    if len(records) < 2 or capacity < 1:
        return
    indices = np.linspace(0, len(records)-1, min(len(records), capacity+1), dtype=int)
    points = np.array([records[i][22:25] for i in indices])
    _polyline(scene, points, [.1, .5, .9, 1.])


class TargetOverlay:
    """Forward kinematics of raw angular commands, evaluated in private scratch data.

    The orange curve is the tool path implied by the notebook commands. It is
    not a new Cartesian reference, and never supplies feedback or moves the plant.
    """
    def __init__(self, experiment):
        self.e = experiment
        self.scratch = mujoco.MjData(experiment.m)
        self.tip = experiment.m.site('tool_tip').id
        config = deepcopy(experiment.config['trajectory'])
        config['cycles'] = 1
        trajectory = ReplicaTrajectory(config)
        indices = np.linspace(0, len(trajectory.phases)-1,
                              min(241, len(trajectory.phases)), dtype=int)
        self.path = np.array([self.position(trajectory.sample(i)[0]) for i in indices])
        # Close the geometric outline even when the phase step does not divide 360.
        self.path = np.vstack([self.path, self.path[0]])

    def position(self, command_deg):
        e = self.e
        self.scratch.qpos[e.qadr] = e.home+np.deg2rad(command_deg)*e.gears/e.signed_gears
        mujoco.mj_forward(e.m, self.scratch)
        return self.scratch.site_xpos[self.tip].copy()

    def draw(self, scene, reset=True):
        if reset:
            scene.ngeom = 0
        # Reserve one geometry for the moving marker, including tiny scenes.
        if scene.maxgeom-scene.ngeom < 1:
            return
        marker = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(marker, mujoco.mjtGeom.mjGEOM_SPHERE,
                           np.array([.009, 0., 0.]), self.position(self.e.command_deg),
                           np.eye(3).ravel(), np.array([1., .85, 0., 1.], dtype=np.float32))
        scene.ngeom += 1
        # Keep room for the actual trace even if the configured path is long.
        path_budget = max(0, min(241, (scene.maxgeom-scene.ngeom)//2))
        if path_budget:
            indices = np.linspace(0, len(self.path)-1, min(len(self.path), path_budget+1), dtype=int)
            _polyline(scene, self.path[indices], [1., .5, .05, 1.], width=.0014)
        draw_tool_trace(scene, self.e.records, reset=False)


def run_viewer(experiment, show_hud=True):
    from mujoco import viewer as mjviewer
    e = experiment
    overlay = TargetOverlay(e)
    hud = RunHUD(e) if show_hud else None
    print('Viewer: orange = commanded tool path; yellow = current target; blue = actual tool trace.', flush=True)
    with mjviewer.launch_passive(e.m, e.d, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [.06, 0, .19]
            viewer.cam.distance = .78
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -15
            viewer.opt.geomgroup[3] = 0  # Coarse collision proxies are hidden.
            overlay.draw(viewer.user_scn)
        if hud is not None:
            viewer.set_texts(hud.texts())
        batch = max(1, round(1/(60*e.m.opt.timestep)))
        while viewer.is_running() and e.count < e.total_steps:
            start = time.perf_counter()
            steps = min(batch, e.total_steps-e.count)
            with viewer.lock():
                for _ in range(steps):
                    e.step()
                overlay.draw(viewer.user_scn)
            # Text requests synchronize with the render thread: keep them outside
            # the physics/viewer lock to avoid blocking the renderer.
            if hud is not None:
                viewer.set_texts(hud.texts())
            viewer.sync()
            time.sleep(max(0, steps*e.m.opt.timestep-(time.perf_counter()-start)))
