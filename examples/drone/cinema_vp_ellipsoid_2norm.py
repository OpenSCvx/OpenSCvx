"""Cinema viewpoint planning: oriented ellipsoid inside a 2-norm viewcone.

Same 6-DoF mission as ``cinema_vp.py``, with exact containment of
``E = { μ + L v : ‖v‖₂ ≤ 1 }`` in the Lorentz cone

    C₂ = { r : ‖A r‖₂ ≤ cᵀ r }

via depth + S-procedure ``M(λ) ⪯ 0`` (nonnegative control ``fov_tau``).
See ``ellipsoid_in_2norm_cone.tex`` for the derivation.
"""

from __future__ import annotations

import os
import sys

import jax.numpy as jnp
import numpy as np
import numpy.linalg as la

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import openscvx as ox
from examples.drone._residuals import (
    keypoint_positions,
    plot_constraint_residuals,
    quat_to_dcm,
)
from examples.plotting_viser import create_animated_plotting_server
from openscvx import Problem
from openscvx.utils import get_kp_pose

n = 12
total_time = 40.0

# ── Vehicle ──────────────────────────────────────────────────────────────────

position = ox.State("position", shape=(3,))
position.max = np.array([200.0, 100, 50])
position.min = np.array([-100.0, -100, -10])
position.initial = np.array([8.0, -0.2, 2.2])
position.final = [("free", -10.0), ("free", 0), ("free", 2)]

velocity = ox.State("velocity", shape=(3,))
velocity.max = np.array([100.0, 100, 100])
velocity.min = np.array([-100.0, -100, -100])
velocity.initial = np.zeros(3)
velocity.final = [("free", 0), ("free", 0), ("free", 0)]

attitude = ox.State("attitude", shape=(4,))
attitude.max = np.ones(4)
attitude.min = -np.ones(4)
attitude.initial = [("free", 1.0), ("free", 0), ("free", 0), ("free", 0)]
attitude.final = [("free", 1.0), ("free", 0), ("free", 0), ("free", 0)]

angular_velocity = ox.State("angular_velocity", shape=(3,))
angular_velocity.max = np.array([10.0, 10, 10])
angular_velocity.min = np.array([-10.0, -10, -10])
angular_velocity.initial = [("free", 0), ("free", 0), ("free", 0)]
angular_velocity.final = [("free", 0), ("free", 0), ("free", 0)]

fuel = ox.State("fuel", shape=(1,))
fuel.max = np.array([2000.0])
fuel.min = np.array([0.0])
fuel.initial = np.array([0.0])
fuel.final = [("minimize", 0)]

time = ox.Time(initial=0.0, final=total_time, min=0.0, max=total_time)

thrust_force = ox.Control("thrust_force", shape=(3,))
thrust_force.max = np.array([0.0, 0, 4.179446268 * 9.81])
thrust_force.min = np.zeros(3)
thrust_force.guess = np.repeat([[0.0, 0, 10]], n, axis=0)

torque = ox.Control("torque", shape=(3,))
torque.max = np.array([18.665, 18.665, 0.55562])
torque.min = -torque.max
torque.guess = np.zeros((n, 3))

# S-procedure multiplier λ ≥ 0
fov_tau = ox.Control("fov_tau", shape=(1,))
fov_tau.min = np.array([0.0])
fov_tau.max = np.array([1e3])
fov_tau.guess = np.full((n, 1), 5.0)

init_pose = np.array([13.0, 0.0, 2.0])
min_range, max_range = 2.0, 12.0

# ── Camera (2-norm cone) ─────────────────────────────────────────────────────

n_subs = 1
alpha_x = alpha_y = 5.0
A_cone = np.diag([1 / np.tan(np.pi / alpha_x), 1 / np.tan(np.pi / alpha_y), 0.0])
c = np.array([0.0, 0.0, 1.0])
norm_type = 2
R_sb = jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

# ── Subject ellipsoid ────────────────────────────────────────────────────────

semi_axes = np.array([1.0, 1.5, 2.0])
r_max = float(np.max(semi_axes))


def _rpy_matrix(yaw_deg, pitch_deg, roll_deg):
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    return Rz @ Ry @ Rx


R_ell = _rpy_matrix(35.0, 20.0, 10.0)
L_world = R_ell @ np.diag(semi_axes)
H = A_cone.T @ A_cone - np.outer(c, c)

# ── E ⊂ C₂ helpers (depth + S-procedure) ─────────────────────────────────────


def _s_procedure_matrix(mu, L_s, lam):
    Q = L_s.T @ H @ L_s
    w = L_s.T @ H @ mu
    alpha = mu.T @ H @ mu
    lam_I = ox.linalg.Diag(ox.Concat(lam, lam, lam))
    w_row = ox.Stack([w])
    return ox.Block([[alpha + lam, w_row], [ox.linalg.Transpose(w_row), Q - lam_I]])


def ellipsoid_viewcone_residuals(mu, L_s, lam):
    """Depth and λ_max(M(λ)) ≤ 0 residuals for E ⊂ C₂."""
    depth = ox.linalg.Norm(L_s.T @ c) - (c @ mu)
    M = _s_procedure_matrix(mu, L_s, lam)
    sigma = ox.linalg.Norm(M, ord="fro") + 1.0
    return [depth, ox.linalg.Norm(M + sigma * np.eye(4), ord=2) - sigma]


# ── Dynamics ─────────────────────────────────────────────────────────────────

states = [position, velocity, attitude, angular_velocity, fuel, time]
controls = [thrust_force, torque, fov_tau]

m, g_const = 1.0, -9.18
J_b = jnp.ones(3)
attitude_normalized = attitude / ox.linalg.Norm(attitude)
all_controls = ox.Concat(thrust_force, torque)

dynamics = {
    "position": velocity,
    "velocity": (1.0 / m) * ox.spatial.QDCM(attitude_normalized) @ thrust_force
    + np.array([0.0, 0, g_const]),
    "attitude": 0.5 * ox.spatial.SSMP(angular_velocity) @ attitude_normalized,
    "angular_velocity": ox.linalg.Diag(1.0 / J_b)
    @ (torque - ox.spatial.SSM(angular_velocity) @ ox.linalg.Diag(J_b) @ angular_velocity),
    "fuel": ox.linalg.Norm(all_controls),
    "time": 1.0,
}


def get_kp_pose_symbolic(t_expr, init_pose_):
    t_angle = t_expr / 40.0 * (2 * np.pi)
    x_pos = 20.0 * ox.Sin(t_angle)
    return ox.Concat(x_pos, x_pos * ox.Cos(t_angle), 0.5 * x_pos * ox.Sin(t_angle)) + init_pose_


# ── Constraints ──────────────────────────────────────────────────────────────

constraints = []
for state in states:
    constraints.extend([ox.ctcs(state <= state.max), ox.ctcs(state.min <= state)])

kp = get_kp_pose_symbolic(time[0], init_pose)
R_body = ox.spatial.QDCM(attitude)
mu = R_sb @ R_body.T @ (kp - position)
L_s = R_sb @ R_body.T @ L_world

for residual in ellipsoid_viewcone_residuals(mu, L_s, fov_tau[0]):
    constraints.append(ox.ctcs(residual <= 0.0, penalty="smooth_relu"))

constraints.extend(
    [
        ox.ctcs((min_range + r_max) - ox.linalg.Norm(kp - position) <= 0.0, penalty="smooth_relu"),
        ox.ctcs(ox.linalg.Norm(kp - position) - (max_range - r_max) <= 0.0, penalty="smooth_relu"),
    ]
)

# ── Guess ────────────────────────────────────────────────────────────────────

time_bar = np.linspace(0, total_time, n)
position_bar = get_kp_pose(time_bar, init_pose) + np.array([-5.0, 0.2, 0.2])
attitude_bar = np.tile([1.0, 0, 0, 0], (n, 1))
b = R_sb @ np.array([0.0, 1, 0])
for k in range(n):
    a = get_kp_pose(time_bar[k], init_pose) - position_bar[k]
    q = np.hstack((np.sqrt(la.norm(a) ** 2 + la.norm(b) ** 2) + a @ b, np.cross(b, a)))
    attitude_bar[k] = q / la.norm(q)

velocity.guess = np.zeros((n, 3))
attitude.guess = attitude_bar
angular_velocity.guess = np.zeros((n, 3))
fuel.guess = np.zeros((n, 1))

problem = Problem(
    dynamics=dynamics,
    states=states,
    controls=controls,
    time=time,
    constraints=constraints,
    N=n,
    licq_max=1e-8,
    float_dtype="float64",
    algorithm={
        "lam_prox": 1e-1,
        "lam_vc": 1e2,
        "lam_cost": 1e-4,
        "ep_tr": 1e-9,
        "autotuner": ox.ConstantProximalWeight(),
    },
)


def plot_residuals(results, pdf_path=None):
    """Residuals ``g <= 0``: depth, S-procedure ``λ_max(M(λ))``, and the two range bounds."""
    traj = results.trajectory
    t = np.asarray(traj["time"], dtype=float).reshape(-1)
    pos = np.asarray(traj["position"], dtype=float)
    att = np.asarray(traj["attitude"], dtype=float)
    lam = np.asarray(traj["fov_tau"], dtype=float).reshape(len(t), -1)[:, 0]
    kp = keypoint_positions(t, get_kp_pose, init_pose)
    R_sb_np, H_np = np.asarray(R_sb), np.asarray(H)

    depth = np.zeros(len(t))
    lam_max = np.zeros(len(t))
    for k in range(len(t)):
        R_s = R_sb_np @ quat_to_dcm(att[k]).T
        mu_k = R_s @ (kp[k] - pos[k])
        L_k = R_s @ L_world
        depth[k] = la.norm(L_k.T @ c) - c @ mu_k
        w = L_k.T @ H_np @ mu_k
        M = np.zeros((4, 4))
        M[0, 0] = mu_k @ H_np @ mu_k + lam[k]
        M[0, 1:] = M[1:, 0] = w
        M[1:, 1:] = L_k.T @ H_np @ L_k - lam[k] * np.eye(3)
        lam_max[k] = np.linalg.eigvalsh(M)[-1]
    rng = la.norm(kp - pos, axis=1)

    return plot_constraint_residuals(
        results,
        t,
        [
            {"y": depth, "ylabel": r"$g_{\mathrm{depth}}$"},
            {"y": lam_max, "ylabel": r"$\lambda_{\max}(M(\lambda))$"},
            {"y": (min_range + r_max) - rng, "ylabel": r"$g_{r_{\min}}$"},
            {"y": rng - (max_range - r_max), "ylabel": r"$g_{r_{\max}}$"},
        ],
        title="Constraint residuals",
        pdf_path=pdf_path,
        ncols=2,
    )


plotting_dict = {
    "n_subs": n_subs,
    "alpha_x": alpha_x,
    "alpha_y": alpha_y,
    "R_sb": R_sb,
    "norm_type": norm_type,
    "min_range": min_range,
    "max_range": max_range,
    "subject_ellipsoid_semi_axes": semi_axes,
    "subject_ellipsoid_axes": R_ell,
}

if __name__ == "__main__":
    # ``--export-viser [PATH]`` writes the docs home-page recording (plus the camera
    # view, with the ellipsoid's image, as picture-in-picture data) instead of serving.
    from examples._viser_embed_export import (
        default_recording_path,
        export_handle_and_exit,
        export_sensor_pip_json,
        parse_export_viser_path,
        set_initial_camera_look_at_trajectory,
        thin_trajectory,
    )

    export_path = parse_export_viser_path(
        default_output=default_recording_path("cinema_vp_ellipsoid_2norm")
    )

    problem.initialize()
    problem.solve()
    results = problem.post_process()
    if export_path is not None:
        thin_trajectory(results)  # keeps the docs recording small

    traj_time = results.trajectory["time"].flatten()
    plotting_dict["init_poses"] = [np.asarray(get_kp_pose(traj_time, init_pose))]
    results.update(plotting_dict)

    if export_path is not None:
        export_fps, export_keyframes = 24.0, 160
        handle = create_animated_plotting_server(
            results,
            thrust_key="thrust_force",
            viewcone_scale=10.0,
            show_grid=False,
            controls="manual",
        )
        pos_traj = np.asarray(results.trajectory["position"], dtype=np.float64)
        export_sensor_pip_json(
            export_path.with_suffix(".pip.json"),
            [
                {
                    "label": "Camera view",
                    "color": (80, 200, 255),
                    "positions": pos_traj,
                    "attitudes": np.asarray(results.trajectory["attitude"], dtype=np.float64),
                    "R_sb": R_sb,
                    "fov": float(np.tan(np.pi / alpha_x)),
                    "targets": [
                        {
                            "label": "Subject",
                            "color": (255, 120, 80),  # subject ellipsoid color in the scene
                            "positions": plotting_dict["init_poses"][0],
                            "shape": L_world,
                        }
                    ],
                }
            ],
            n_frames=handle.n_frames,
            fps=export_fps,
            max_keyframes=export_keyframes,
        )
        set_initial_camera_look_at_trajectory(
            handle.server, pos_traj, eye_offset=(14.0, -44.0, 30.0)
        )
        handle.server.initial_camera.fov = float(np.deg2rad(50.0))
        export_handle_and_exit(handle, export_path, fps=export_fps, max_keyframes=export_keyframes)

    traj_server = create_animated_plotting_server(
        results, thrust_key="thrust_force", viewcone_scale=10.0
    )
    # create_scp_animated_plotting_server(results, attitude_stride=3, frame_duration_ms=200)
    # create_snapshot_plotting_server(results, viewcone_scale=10.0, initial_n_snapshots=5)
    plot_residuals(results, pdf_path="figures/cinema_vp_ellipsoid_2norm_residuals.pdf")
    # plot_camera_view(results, plotting_dict).show()
    # plot_camera_animation(results, plotting_dict).show()
    traj_server.sleep_forever()
