"""Cinema viewpoint planning with motion-blur cost.

- 6-DoF quadrotor, continuous FOV + range CTCS (same mission as cinema_vp)
- Sensor-frame keypoint is a named geometric expression (not a State)
- Objective: minimize integrated ``||v_{s,xy}||²`` from analytic sensor-frame velocity
- CTCS upper bound on ``||v_s||_2`` (full sensor-frame keypoint velocity)
- No fuel state
"""

from __future__ import annotations

import os
import sys
import time as time_mod

import jax.numpy as jnp
import numpy as np
import numpy.linalg as la

current_dir = os.path.dirname(os.path.abspath(__file__))
grandparent_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(grandparent_dir)

import openscvx as ox
from examples.plotting import plot_camera_animation, plot_camera_view
from examples.plotting_viser import (
    create_animated_plotting_server,
    create_scp_animated_plotting_server,
    create_snapshot_plotting_server,
)
from openscvx import Problem
from openscvx.utils import get_kp_pose

# ── Mission / vehicle / camera (match cinema_vp.py) ──────────────────────────

N = 12
TOTAL_TIME = 40.0

INIT_POSE = np.array([13.0, 0.0, 2.0])
MIN_RANGE = 4.0
MAX_RANGE = 16.0

N_SUBS = 1
ALPHA_X = 6.0
ALPHA_Y = 8.0
A_CONE = np.diag(
    [
        1 / np.tan(np.pi / ALPHA_X),
        1 / np.tan(np.pi / ALPHA_Y),
        0,
    ]
)
C_BORESIGHT = jnp.array([0.0, 0.0, 1.0])
NORM_TYPE = "inf"
R_SB = jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

MASS = 1.0
G_CONST = -9.18
J_B = 1e0 * jnp.array([1.0, 1.0, 1.0])

LOOP_TIME = 40.0
LOOP_RADIUS = 20.0

POSITION_INITIAL = np.array([8.0, -0.2, 2.2])
POSITION_OFFSET = np.array([5.0, 0.2, 0.2])
BLUR_MAX = 1e6


# ── Keypoint pose / velocity ─────────────────────────────────────────────────


def get_kp_pose_symbolic(t_expr, init_pose):
    """Symbolic twin of ``openscvx.utils.get_kp_pose``."""
    t_angle = t_expr / LOOP_TIME * (2 * np.pi)
    x_pos = LOOP_RADIUS * ox.Sin(t_angle)
    y_pos = x_pos * ox.Cos(t_angle)
    z_pos = 0.5 * x_pos * ox.Sin(t_angle)
    return ox.Concat(x_pos, y_pos, z_pos) + init_pose


def get_kp_vel_symbolic(t_expr):
    """Analytic inertial velocity of the cinema keypoint trajectory."""
    omega = 2 * np.pi / LOOP_TIME
    t_angle = t_expr / LOOP_TIME * (2 * np.pi)
    vx = LOOP_RADIUS * omega * ox.Cos(t_angle)
    vy = LOOP_RADIUS * omega * ox.Cos(2.0 * t_angle)
    vz = LOOP_RADIUS * omega * ox.Sin(t_angle) * ox.Cos(t_angle)
    return ox.Concat(vx, vy, vz)


def get_kp_vel(t, init_pose=None):
    """Numpy/JAX keypoint velocity (``init_pose`` unused; API mirrors pose helper)."""
    del init_pose
    omega = 2 * jnp.pi / LOOP_TIME
    t_angle = t / LOOP_TIME * (2 * jnp.pi)
    vx = LOOP_RADIUS * omega * jnp.cos(t_angle)
    vy = LOOP_RADIUS * omega * jnp.cos(2 * t_angle)
    vz = LOOP_RADIUS * omega * jnp.sin(t_angle) * jnp.cos(t_angle)
    return jnp.array([vx, vy, vz]).T


# ── Sensor-frame kinematics ──────────────────────────────────────────────────


def sensor_frame_velocity(attitude, angular_velocity, velocity, kp_vel, p_s_ref, R_sb=R_SB):
    """Sensor-frame velocity of a point given its sensor-frame coordinates."""
    q_norm = ox.linalg.Norm(attitude)
    attitude_normalized = attitude / q_norm
    R_sb_np = np.asarray(R_sb)
    p_b = R_sb_np.T @ p_s_ref
    rel_vel_b = ox.spatial.QDCM(attitude_normalized).T @ (kp_vel - velocity)
    return R_sb_np @ (-ox.spatial.SSM(angular_velocity) @ p_b + rel_vel_b)


def blur_running_cost(p_s_dot):
    """Quadratic xy sensor-frame speed: ``||v_s_xy||²``."""
    return p_s_dot[0] ** 2 + p_s_dot[1] ** 2


def p_s_geometric(attitude, position, kp_pose, R_sb=R_SB):
    """Keypoint resolved in the sensor frame from inertial geometry."""
    q_norm = ox.linalg.Norm(attitude)
    attitude_normalized = attitude / q_norm
    return np.asarray(R_sb) @ ox.spatial.QDCM(attitude_normalized).T @ (kp_pose - position)


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Body-to-inertial DCM from a ``[w, x, y, z]`` quaternion."""
    q = np.asarray(q, dtype=float)
    q = q / la.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def build_lookat_guesses(
    n: int = N,
    total_time: float = TOTAL_TIME,
    init_pose=INIT_POSE,
    offset=None,
):
    """Cinema-style position / attitude seed that tracks the keypoint."""
    time_bar = np.linspace(0.0, total_time, n)
    if offset is None:
        offset = POSITION_OFFSET
    position_bar = np.asarray(get_kp_pose(time_bar, init_pose)) + np.asarray(offset)
    attitude_bar = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    b = np.asarray(R_SB) @ np.array([0.0, 1.0, 0.0])
    for k in range(n):
        kp = np.asarray(get_kp_pose(time_bar[k], init_pose))
        a = kp - position_bar[k]
        q_xyz = np.cross(b, a)
        q_w = np.sqrt(la.norm(a) ** 2 + la.norm(b) ** 2) + np.dot(a, b)
        q_no_norm = np.hstack((q_w, q_xyz))
        attitude_bar[k] = q_no_norm / la.norm(q_no_norm)

    return {
        "time_bar": time_bar,
        "position_bar": position_bar,
        "velocity_bar": np.zeros((n, 3)),
        "attitude_bar": attitude_bar,
        "angular_velocity_bar": np.zeros((n, 3)),
        "blur_bar": np.zeros((n, 1)),
    }


def _sensor_frame_velocity_np(q, omega, vel, kp_vel, p_s, R_sb=R_SB):
    R_sb_np = np.asarray(R_sb)
    C_BI = quat_to_dcm(q)
    p_b = R_sb_np.T @ p_s
    rel_vel_b = C_BI.T @ (kp_vel - vel)
    return R_sb_np @ (-np.cross(omega, p_b) + rel_vel_b)


def recompute_metrics(results, *, label: str, solve_wall_s: float, init_pose=INIT_POSE):
    """Print motion-blur metrics using geometrically recomputed blur."""
    traj = results.trajectory
    t = np.asarray(traj["time"], dtype=float).reshape(-1)
    pos = np.asarray(traj["position"], dtype=float)
    vel = np.asarray(traj["velocity"], dtype=float)
    att = np.asarray(traj["attitude"], dtype=float)
    omega = np.asarray(traj["angular_velocity"], dtype=float)
    thrust = np.asarray(traj["thrust_force"], dtype=float)
    torque_traj = np.asarray(traj["torque"], dtype=float)

    kp = np.asarray(get_kp_pose(t, init_pose))
    kp_vel = np.asarray(get_kp_vel(t))
    if kp.ndim == 1:
        kp = kp.reshape(1, -1)
        kp_vel = kp_vel.reshape(1, -1)

    R_sb_np = np.asarray(R_SB)
    A = np.asarray(A_CONE)
    c = np.asarray(C_BORESIGHT)

    blur_rate = np.zeros(len(t))
    fov_res = np.zeros(len(t))
    range_min_res = np.zeros(len(t))
    range_max_res = np.zeros(len(t))
    ctrl_rate = np.zeros(len(t))

    for k in range(len(t)):
        C_BI = quat_to_dcm(att[k])
        p_s = R_sb_np @ C_BI.T @ (kp[k] - pos[k])
        v_s = _sensor_frame_velocity_np(att[k], omega[k], vel[k], kp_vel[k], p_s)
        blur_rate[k] = float(v_s[0] ** 2 + v_s[1] ** 2)

        if NORM_TYPE == "inf":
            cone = float(np.linalg.norm(A @ p_s, ord=np.inf))
        else:
            cone = float(np.linalg.norm(A @ p_s, ord=float(NORM_TYPE)))
        fov_res[k] = cone - float(c @ p_s)
        rng = float(la.norm(kp[k] - pos[k]))
        range_min_res[k] = MIN_RANGE - rng
        range_max_res[k] = rng - MAX_RANGE
        ctrl_rate[k] = float(la.norm(np.concatenate([thrust[k], torque_traj[k]])))

    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    blur_geom = float(trapz(blur_rate, t))
    ctrl_effort = float(trapz(ctrl_rate, t))

    blur_opt = None
    if "blur" in traj:
        blur_opt = float(np.asarray(traj["blur"]).reshape(-1)[-1])

    n_iters = len(getattr(results, "X", []) or [])
    ctcs = getattr(results, "ctcs_violation", None)
    ctcs_max = float(np.max(np.abs(ctcs))) if ctcs is not None else float("nan")

    print(f"\n=== Motion-blur metrics [{label}] ===")
    print(f"  converged:              {bool(np.asarray(results.converged).reshape(-1)[0])}")
    print(f"  SCP iterations:         {n_iters}")
    print(f"  solve wall time [s]:    {solve_wall_s:.3f}")
    if blur_opt is not None:
        print(f"  terminal blur (opt):    {blur_opt:.6g}")
    print(f"  terminal blur (geom):   {blur_geom:.6g}")
    print(f"  max FOV residual:       {float(np.max(fov_res)):.6g}")
    print(f"  max range-min residual: {float(np.max(range_min_res)):.6g}")
    print(f"  max range-max residual: {float(np.max(range_max_res)):.6g}")
    print(f"  max |CTCS| (post):      {ctcs_max:.6g}")
    print(f"  control effort ∫||u||:  {ctrl_effort:.6g}")
    return {
        "label": label,
        "blur_opt": blur_opt,
        "blur_geom": blur_geom,
        "n_iters": n_iters,
        "solve_wall_s": solve_wall_s,
        "fov_max": float(np.max(fov_res)),
        "range_min_max": float(np.max(range_min_res)),
        "range_max_max": float(np.max(range_max_res)),
        "ctrl_effort": ctrl_effort,
    }


def solve_and_report(problem, *, label: str = "blur"):
    """Initialize, solve, post-process, and print motion-blur metrics."""
    problem.initialize()
    t0 = time_mod.perf_counter()
    results = problem.solve()
    solve_wall_s = time_mod.perf_counter() - t0
    results = problem.post_process()
    metrics = recompute_metrics(results, label=label, solve_wall_s=solve_wall_s)
    return results, metrics


# ── States / controls ────────────────────────────────────────────────────────

position = ox.State("position", shape=(3,))
position.max = np.array([200.0, 100.0, 50.0])
position.min = np.array([-100.0, -100.0, -10.0])
position.initial = POSITION_INITIAL.copy()
position.final = [("free", -10.0), ("free", 0.0), ("free", 2.0)]

velocity = ox.State("velocity", shape=(3,))
velocity.max = np.array([100.0, 100.0, 100.0])
velocity.min = np.array([-100.0, -100.0, -100.0])
velocity.initial = np.array([0.0, 0.0, 0.0])
velocity.final = [("free", 0.0), ("free", 0.0), ("free", 0.0)]

attitude = ox.State("attitude", shape=(4,))
attitude.max = np.array([1.0, 1.0, 1.0, 1.0])
attitude.min = np.array([-1.0, -1.0, -1.0, -1.0])
attitude.initial = [("free", 1.0), ("free", 0.0), ("free", 0.0), ("free", 0.0)]
attitude.final = [("free", 1.0), ("free", 0.0), ("free", 0.0), ("free", 0.0)]

angular_velocity = ox.State("angular_velocity", shape=(3,))
angular_velocity.max = np.array([10.0, 10.0, 10.0])
angular_velocity.min = np.array([-10.0, -10.0, -10.0])
angular_velocity.initial = [("free", 0.0), ("free", 0.0), ("free", 0.0)]
angular_velocity.final = [("free", 0.0), ("free", 0.0), ("free", 0.0)]

blur = ox.State("blur", shape=(1,))
blur.max = np.array([BLUR_MAX])
blur.min = np.array([0.0])
blur.initial = np.array([0.0])
blur.final = [ox.Minimize(0.0)]

time = ox.Time(initial=0.0, final=TOTAL_TIME, min=0.0, max=TOTAL_TIME)

thrust_force = ox.Control("thrust_force", shape=(3,))
thrust_force.max = np.array([0.0, 0.0, 4.179446268 * 9.81])
thrust_force.min = np.array([0.0, 0.0, 0.0])
thrust_force.guess = np.repeat(np.array([[0.0, 0.0, 10.0]]), N, axis=0)

torque = ox.Control("torque", shape=(3,))
torque.max = 1e2 * np.array([18.665, 18.665, 0.55562])
torque.min = 1e2 * np.array([-18.665, -18.665, -0.55562])
torque.guess = np.zeros((N, 3))

states = [position, velocity, attitude, angular_velocity, blur, time]
controls = [thrust_force, torque]

# ── Dynamics ─────────────────────────────────────────────────────────────────

J_b_inv = 1.0 / J_B
J_b_diag = ox.linalg.Diag(J_B)

attitude_normalized = attitude# / ox.linalg.Norm(attitude)
kp_pose = get_kp_pose_symbolic(time[0], INIT_POSE)
kp_vel = get_kp_vel_symbolic(time[0])
p_s = p_s_geometric(attitude_normalized, position, kp_pose, R_SB)
p_s_dot = sensor_frame_velocity(
    attitude_normalized, angular_velocity, velocity, kp_vel, p_s, R_SB
)

dynamics = {
    "position": velocity,
    "velocity": (1.0 / MASS) * ox.spatial.QDCM(attitude_normalized) @ thrust_force
    + np.array([0.0, 0.0, G_CONST], dtype=np.float64),
    "attitude": 0.5 * ox.spatial.SSMP(angular_velocity) @ attitude_normalized,
    "angular_velocity": ox.linalg.Diag(J_b_inv)
    @ (torque - ox.spatial.SSM(angular_velocity) @ J_b_diag @ angular_velocity),
    "blur": blur_running_cost(p_s_dot),
    "time": 1.0,
}

# ── Constraints ──────────────────────────────────────────────────────────────

constraints = []
for state in states:
    constraints.extend([ox.ctcs(state <= state.max), ox.ctcs(state.min <= state)])

vp_constraint = (
    ox.linalg.Norm(A_CONE @ p_s, ord=NORM_TYPE) - (C_BORESIGHT.T @ p_s)
)
min_range_constraint = MIN_RANGE - ox.linalg.Norm(kp_pose - position)
max_range_constraint = ox.linalg.Norm(kp_pose - position) - MAX_RANGE

# Cap instantaneous sensor-frame keypoint speed (full 3D 2-norm).
SENSOR_VEL_MAX = 0.4  # [m/s]
sensor_vel_constraint = ox.linalg.Norm(p_s_dot) - SENSOR_VEL_MAX

constraints.extend(
    [
        ox.ctcs(1E2 * vp_constraint <= 0.0, penalty="smooth_relu"),
        ox.ctcs(min_range_constraint <= 0.0),
        ox.ctcs(max_range_constraint <= 0.0),
        ox.ctcs(sensor_vel_constraint <= 0.0),
    ]
)

# ── Guesses ──────────────────────────────────────────────────────────────────

guesses = build_lookat_guesses()
attitude.guess = guesses["attitude_bar"]
angular_velocity.guess = guesses["angular_velocity_bar"]
blur.guess = guesses["blur_bar"]

problem = Problem(
    dynamics=dynamics,
    states=states,
    controls=controls,
    time=time,
    constraints=constraints,
    N=N,
    licq_max=1e-8,
    float_dtype="float64",
    algorithm={
        "lam_prox": 4e-1,
        "lam_cost": 1e2,
        "autotuner": ox.ConstantProximalWeight(),
    },
)

plotting_dict = {
    "n_subs": N_SUBS,
    "alpha_x": ALPHA_X,
    "alpha_y": ALPHA_Y,
    "R_sb": R_SB,
    "norm_type": NORM_TYPE,
    "min_range": MIN_RANGE,
    "max_range": MAX_RANGE,
}

if __name__ == "__main__":
    results, _metrics = solve_and_report(problem, label="blur")

    traj_time = results.trajectory["time"].flatten()
    target_trajectory = np.asarray(get_kp_pose(traj_time, INIT_POSE))
    plotting_dict["init_poses"] = [target_trajectory]
    results.update(plotting_dict)

    if os.environ.get("OPENSCVX_NO_VIZ"):
        sys.exit(0)

    traj_server = create_animated_plotting_server(
        results,
        thrust_key="thrust_force",
        viewcone_scale=10.0,
    )
    _scp_server = create_scp_animated_plotting_server(
        results,
        attitude_stride=3,
        frame_duration_ms=200,
    )
    _snapshot_server = create_snapshot_plotting_server(
        results,
        viewcone_scale=10.0,
        initial_n_snapshots=5,
    )
    plot_camera_view(results, plotting_dict).show()
    plot_camera_animation(results, plotting_dict).show()
    traj_server.sleep_forever()
