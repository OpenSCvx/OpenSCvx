"""Cinema viewpoint planning with an image-plane (UV) speed *bound* (no blur cost).

Same 6-DoF mission, chase seed, vehicle, and keypoint kinematics as
``cinema_vp_blur_pixel.py``, but there is no Mayer blur state. The target
point's pinhole flow is a CTCS inequality

    u = p_{s,xy} / z
    ú = (v_{s,xy} z − p_{s,xy} v_{s,z}) / z²
    ‖ú‖₂ ≤ u_max

and that cap is the only motion-blur model. The objective is min-fuel
(same running cost as ``cinema_vp.py``).

A metric cap ``‖ṗ_s‖₂`` treats range-rate the same as lateral slip; on-axis
looming does not move the image point. The pinhole map (regularized as
``z_soft = √(z² + ε)``, same as ``cinema_vp_blur_pixel.py``) is the UV rate.

Initial inertial velocity is free: a rest start under the look-at FOV has
a large line-of-sight range-rate, and off-axis that still feeds ``ú``.
"""

from __future__ import annotations

import os
import sys
import time as time_mod

import numpy as np
import numpy.linalg as la
import plotly.graph_objects as go

current_dir = os.path.dirname(os.path.abspath(__file__))
grandparent_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(grandparent_dir)

import openscvx as ox
from examples.drone._residuals import plot_constraint_residuals
from examples.drone.cinema_vp_blur_expr import (
    A_CONE,
    ALPHA_X,
    ALPHA_Y,
    C_BORESIGHT,
    G_CONST,
    INIT_POSE,
    J_B,
    MASS,
    MAX_RANGE,
    MIN_RANGE,
    N_SUBS,
    NORM_TYPE,
    POSITION_INITIAL,
    R_SB,
    TOTAL_TIME,
    N,
    _sensor_frame_velocity_np,
    build_lookat_guesses,
    get_kp_pose_symbolic,
    get_kp_vel,
    get_kp_vel_symbolic,
    p_s_geometric,
    quat_to_dcm,
    sensor_frame_velocity,
)
from examples.plotting import plot_camera_animation, plot_camera_view
from examples.plotting_viser import (
    create_animated_plotting_server,
    create_scp_animated_plotting_server,
    create_snapshot_plotting_server,
)
from openscvx import Problem
from openscvx.utils import get_kp_pose

# Behind-the-subject chase; matches ``position.initial`` and ``cinema_vp.py``.
CHASE_OFFSET = np.array([-5.0, 0.2, 0.2])
# Soft depth in the pinhole map. Matches ``cinema_vp_blur_pixel.py``.
Z_REG = 1.0
Z_EPS = 1e-6
SENSOR_VEL_MAX = 0.01  # [1/s] ‖ú‖₂, normalized image-plane speed
FUEL_MAX = 2000.0


def image_plane_velocity(p_s, p_s_dot, z_reg: float = Z_REG):
    """Regularized pinhole flow ``ú = v_xy / z_soft − p_xy v_z / z_soft²``."""
    z_soft = ox.Sqrt(p_s[2] ** 2 + z_reg)
    ux_dot = p_s_dot[0] / z_soft - p_s[0] * p_s_dot[2] / (z_soft * z_soft)
    uy_dot = p_s_dot[1] / z_soft - p_s[1] * p_s_dot[2] / (z_soft * z_soft)
    return ox.Concat(ux_dot, uy_dot)


def _image_plane_velocity_np(p_s, v_s, z_eps: float = Z_EPS) -> np.ndarray:
    z = float(p_s[2]) + z_eps
    return np.array(
        [
            (v_s[0] * p_s[2] - p_s[0] * v_s[2]) / (z * z),
            (v_s[1] * p_s[2] - p_s[1] * v_s[2]) / (z * z),
        ],
        dtype=float,
    )


def recompute_metrics(results, *, label: str, solve_wall_s: float, init_pose=INIT_POSE):
    """Print image-plane speed and viewpoint residuals on the propagated path."""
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

    speed = np.zeros(len(t))
    speed_xy = np.zeros(len(t))
    uv_speed = np.zeros(len(t))
    fov_res = np.zeros(len(t))
    range_min_res = np.zeros(len(t))
    range_max_res = np.zeros(len(t))
    ctrl_rate = np.zeros(len(t))
    depth = np.zeros(len(t))

    for k in range(len(t)):
        C_BI = quat_to_dcm(att[k])
        p_s = R_sb_np @ C_BI.T @ (kp[k] - pos[k])
        v_s = _sensor_frame_velocity_np(att[k], omega[k], vel[k], kp_vel[k], p_s)
        u_dot = _image_plane_velocity_np(p_s, v_s)
        speed[k] = float(la.norm(v_s))
        speed_xy[k] = float(np.hypot(v_s[0], v_s[1]))
        uv_speed[k] = float(np.hypot(u_dot[0], u_dot[1]))
        depth[k] = float(p_s[2])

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
    ctrl_effort = float(trapz(ctrl_rate, t))

    fuel_opt = None
    if "fuel" in traj:
        fuel_opt = float(np.asarray(traj["fuel"]).reshape(-1)[-1])

    n_iters = len(getattr(results, "X", []) or [])
    ctcs = getattr(results, "ctcs_violation", None)
    ctcs_max = float(np.max(np.abs(ctcs))) if ctcs is not None else float("nan")

    print(f"\n=== Image-plane speed bound metrics [{label}] ===")
    print(f"  converged:              {bool(np.asarray(results.converged).reshape(-1)[0])}")
    print(f"  SCP iterations:         {n_iters}")
    print(f"  solve wall time [s]:    {solve_wall_s:.3f}")
    if fuel_opt is not None:
        print(f"  terminal fuel (opt):    {fuel_opt:.6g}")
    print(f"  max ‖ú‖₂ [1/s]:         {float(np.max(uv_speed)):.4g}  (cap {SENSOR_VEL_MAX:g})")
    print(f"  max ‖v_s‖₂ [m/s]:       {float(np.max(speed)):.4g}")
    print(f"  max ‖v_s,xy‖ [m/s]:     {float(np.max(speed_xy)):.4g}")
    print(f"  mean depth z [m]:       {float(np.mean(depth)):.4g}")
    print(f"  max FOV residual:       {float(np.max(fov_res)):.6g}")
    print(f"  max range-min residual: {float(np.max(range_min_res)):.6g}")
    print(f"  max range-max residual: {float(np.max(range_max_res)):.6g}")
    print(f"  max |CTCS| (post):      {ctcs_max:.6g}")
    print(f"  control effort ∫||u||:  {ctrl_effort:.6g}")
    return {
        "label": label,
        "fuel_opt": fuel_opt,
        "time": t,
        "uv_speed": uv_speed,
        "fov_res": fov_res,
        "uv_speed_max": float(np.max(uv_speed)),
        "speed_max": float(np.max(speed)),
        "speed_xy_max": float(np.max(speed_xy)),
        "n_iters": n_iters,
        "solve_wall_s": solve_wall_s,
        "depth_mean": float(np.mean(depth)),
        "fov_max": float(np.max(fov_res)),
        "ctrl_effort": ctrl_effort,
    }


def plot_sensor_vel_residuals(
    results, metrics, *, v_max: float = SENSOR_VEL_MAX, pdf_path=None
) -> go.Figure:
    """Image-plane speed with ``u_max``, plus ``g_uv`` and point LoS (white residual layout)."""
    speed = np.asarray(metrics["uv_speed"], dtype=float).reshape(-1)
    return plot_constraint_residuals(
        results,
        metrics["time"],
        [
            {
                "y": speed,
                "ylabel": r"$\|\dot{u}\|_2$",
                "bound": float(v_max),
                "bound_name": r"$u_{\max}$",
            },
            {"y": speed - float(v_max), "ylabel": r"$g_{\mathrm{uv}}$"},
            {"y": metrics["fov_res"], "ylabel": r"$g_{\mathrm{LoS}}$"},
        ],
        title="Image-plane speed bound",
        pdf_path=pdf_path,
    )


def solve_and_report(problem, *, label: str = "sensor-vel"):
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
# Free: a rest start makes off-axis looming (ṙ p_xy / z²) large at t = 0.
velocity.initial = [("free", 0.0), ("free", 0.0), ("free", 0.0)]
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

fuel = ox.State("fuel", shape=(1,))
fuel.max = np.array([FUEL_MAX])
fuel.min = np.array([0.0])
fuel.initial = np.array([0.0])
fuel.final = [("minimize", 0.0)]

time = ox.Time(initial=0.0, final=TOTAL_TIME, min=0.0, max=TOTAL_TIME)

thrust_force = ox.Control("thrust_force", shape=(3,))
thrust_force.max = np.array([0.0, 0.0, 4.179446268 * 9.81])
thrust_force.min = np.array([0.0, 0.0, 0.0])
thrust_force.guess = np.repeat(np.array([[0.0, 0.0, 10.0]]), N, axis=0)

torque = ox.Control("torque", shape=(3,))
torque.max = 1e2 * np.array([18.665, 18.665, 0.55562])
torque.min = 1e2 * np.array([-18.665, -18.665, -0.55562])
torque.guess = np.zeros((N, 3))

states = [position, velocity, attitude, angular_velocity, fuel, time]
controls = [thrust_force, torque]

# ── Dynamics ─────────────────────────────────────────────────────────────────

J_b_inv = 1.0 / J_B
J_b_diag = ox.linalg.Diag(J_B)

# Match blur_pixel: do not renormalize here. ``p_s_geometric`` / sensor
# velocity already unit-normalize the quaternion internally.
attitude_normalized = attitude
kp_pose = get_kp_pose_symbolic(time[0], INIT_POSE)
kp_vel = get_kp_vel_symbolic(time[0])
p_s = p_s_geometric(attitude_normalized, position, kp_pose, R_SB)
p_s_dot = sensor_frame_velocity(
    attitude_normalized, angular_velocity, velocity, kp_vel, p_s, R_SB
)
u_dot = image_plane_velocity(p_s, p_s_dot)
all_controls = ox.Concat(thrust_force, torque)

dynamics = {
    "position": velocity,
    "velocity": (1.0 / MASS) * ox.spatial.QDCM(attitude_normalized) @ thrust_force
    + np.array([0.0, 0.0, G_CONST], dtype=np.float64),
    "attitude": 0.5 * ox.spatial.SSMP(angular_velocity) @ attitude_normalized,
    "angular_velocity": ox.linalg.Diag(J_b_inv)
    @ (torque - ox.spatial.SSM(angular_velocity) @ J_b_diag @ angular_velocity),
    "fuel": ox.linalg.Norm(all_controls),
    "time": 1.0,
}

# ── Constraints ──────────────────────────────────────────────────────────────

constraints = []
for state in states:
    constraints.extend([ox.ctcs(state <= state.max), ox.ctcs(state.min <= state)])

vp_constraint = ox.linalg.Norm(A_CONE @ p_s, ord=NORM_TYPE) - (C_BORESIGHT.T @ p_s)
min_range_constraint = MIN_RANGE - ox.linalg.Norm(kp_pose - position)
max_range_constraint = ox.linalg.Norm(kp_pose - position) - MAX_RANGE
# Image-plane (UV) 2-norm cap. The look-at + matching-velocity seed has
# ú = 0; the JAX 2-norm JVP is defined there (zero subgradient).
sensor_vel_constraint = (
    ox.linalg.Norm(u_dot) - SENSOR_VEL_MAX
)

constraints.extend(
    [
        ox.ctcs(1E2 * vp_constraint <= 0.0, penalty="squared_relu"),
        ox.ctcs(min_range_constraint <= 0.0, penalty="smooth_relu"),
        ox.ctcs(max_range_constraint <= 0.0, penalty="smooth_relu"),
        ox.ctcs(4E2 * sensor_vel_constraint <= 0.0, idx=1, penalty="squared_relu"),
    ]
)

# ── Guesses ──────────────────────────────────────────────────────────────────

guesses = build_lookat_guesses(offset=CHASE_OFFSET)
position.guess = guesses["position_bar"]
# Perfect chase: ú = 0 on the look-at seed, so the speed cap is inactive.
velocity.guess = np.array(get_kp_vel(guesses["time_bar"]), dtype=float, copy=True)
attitude.guess = guesses["attitude_bar"]
angular_velocity.guess = guesses["angular_velocity_bar"]
fuel.guess = np.zeros((N, 1))

problem = Problem(
    dynamics=dynamics,
    states=states,
    controls=controls,
    time=time,
    constraints=constraints,
    N=N,
    licq_max=1e-18,
    float_dtype="float64",
    algorithm={
        "lam_prox": 8e-1,
        "lam_cost": 1e-4,
        "ep_tr": 1.0e-9,
        "k_max": 400,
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
    results, metrics = solve_and_report(problem, label="sensor-vel")

    traj_time = results.trajectory["time"].flatten()
    target_trajectory = np.asarray(get_kp_pose(traj_time, INIT_POSE))
    plotting_dict["init_poses"] = [target_trajectory]
    results.update(plotting_dict)

    if os.environ.get("OPENSCVX_NO_VIZ"):
        sys.exit(0)

    fig_vel = plot_sensor_vel_residuals(
        results,
        metrics,
        v_max=float(SENSOR_VEL_MAX),
        pdf_path="figures/cinema_vp_sensor_vel_residuals.pdf",
    )
    traj_server = create_animated_plotting_server(
        results,
        thrust_key="thrust_force",
        viewcone_scale=10.0,
        extra_plotly=[(fig_vel, "Sensor velocity")],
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
    fig_vel.show()
    plot_camera_view(results, plotting_dict).show()
    plot_camera_animation(results, plotting_dict).show()
    traj_server.sleep_forever()
