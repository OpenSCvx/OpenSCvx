"""Cinematic viewpoint planning with exact box LoS occlusion.

Same mixed ellipsoid / box cinema mission as ``cinema_vp_occlusion_shapes.py``,
but box line-of-sight uses the **exact** unit-cube halfspace-clipping residual
(Liang–Barsky / ``cinema_vp_occlusion_shapes.tex`` Cor.~box-los) instead of the
conservative circumscribed-ball test of radius ``√3``.

* **Ellipsoids** — same sufficient finite-cylinder residual in the scaled
  unit-ball frame as ``cinema_vp_occlusion_shapes.py``.
* **Boxes** — map to the unit cube, clip the camera→keypoint segment against
  the six faces, and require
  ``Max(α_enter − α_exit, α_enter − 1, −α_exit) ≥ 0``.

Vehicle keep-out remains the exact shape residual for both families.
"""

from __future__ import annotations

import os
import sys

import jax.numpy as jnp
import numpy as np
import numpy.linalg as la

current_dir = os.path.dirname(os.path.abspath(__file__))
grandparent_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(grandparent_dir)

import openscvx as ox
from examples.drone._residuals import (
    fov_residual,
    keypoint_positions,
    plot_constraint_residuals,
    sensor_frame_position,
)
from examples.plotting import plot_camera_animation, plot_camera_view
from examples.plotting_viser import (
    create_animated_plotting_server,
    create_scp_animated_plotting_server,
    create_snapshot_plotting_server,
)
from openscvx import Problem
from openscvx.utils import get_kp_pose

n = 25
total_time = 40.0

# ── States ───────────────────────────────────────────────────────────────────

position = ox.State("position", shape=(3,))
position.max = np.array([200.0, 100.0, 50.0])
position.min = np.array([-100.0, -100.0, -10.0])
position.initial = np.array([8.0, -0.2, 2.2])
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

fuel = ox.State("fuel", shape=(1,))
fuel.max = np.array([2000.0])
fuel.min = np.array([0.0])
fuel.initial = np.array([0.0])
fuel.final = [("minimize", 0.0)]

time = ox.Time(initial=0.0, final=total_time, min=0.0, max=total_time)

# ── Controls ─────────────────────────────────────────────────────────────────

thrust_force = ox.Control("thrust_force", shape=(3,))
thrust_force.max = np.array([0.0, 0.0, 4.179446268 * 9.81])
thrust_force.min = np.array([0.0, 0.0, 0.0])
thrust_force.guess = np.repeat(np.array([[0.0, 0.0, 10.0]]), n, axis=0)

torque = ox.Control("torque", shape=(3,))
torque.max = np.array([18.665, 18.665, 0.55562])
torque.min = np.array([-18.665, -18.665, -0.55562])
torque.guess = np.zeros((n, 3))

init_pose = np.array([13.0, 0.0, 2.0])
min_range = 2.0
max_range = 16.0

### View Planning Params ###
n_subs = 1
alpha_x = 6.0
alpha_y = 8.0
A_cone = np.diag(
    [
        1 / np.tan(np.pi / alpha_x),
        1 / np.tan(np.pi / alpha_y),
        0.0,
    ]
)
c = jnp.array([0.0, 0.0, 1.0])
norm_type = "inf"
R_sb = jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

# Planted on the *nominal* cinema LoS (camera = keypoint + offset). Centers are
# fixed in world frame, so they must stay clear of the *entire* figure-8 KP path
# (not just the plant-time pose) — otherwise the subject flies through a wall.
_CAM_OFFSET = np.array([-5.0, 0.2, 0.2])
_LOS_FRAC = 0.35  # closer to camera keeps bodies off the figure-8 KP ribbon
_KP_CLEARANCE = 0.15  # margin outside each obstacle for the keypoint
_LOS_MARGIN = 0.08  # inflate LoS keep-out slightly so CTCS/propagation stay clear
_DELTA_EPS = 1e-12  # avoid exact 0-divide in per-axis slab clipping


def _los_anchor(t_s, side=0.0):
    """World point on (or beside) the nominal cam→kp LoS at time ``t_s``."""
    kp = np.asarray(get_kp_pose(np.array([t_s]), init_pose))[0]
    cam = kp + _CAM_OFFSET
    los = kp - cam
    los_u = los / la.norm(los)
    perp = np.array([-los_u[1], los_u[0], 0.0])
    pn = la.norm(perp)
    if pn > 1e-9:
        perp = perp / pn
    return cam + _LOS_FRAC * los + side * perp, los_u, perp


def _ellipsoid_obstacle(center, semi_axes, axes=None):
    semi = np.asarray(semi_axes, dtype=float)
    ax = np.eye(3) if axes is None else np.asarray(axes, dtype=float)
    return {
        "shape": "ellipsoid",
        "center": np.asarray(center, dtype=float),
        "semi_axes": semi,
        "inv_scale": 1.0 / semi,
        "axes": ax,
    }


def _box_obstacle(center, half_extents, axes=None):
    half = np.asarray(half_extents, dtype=float)
    ax = np.eye(3) if axes is None else np.asarray(axes, dtype=float)
    return {
        "shape": "box",
        "center": np.asarray(center, dtype=float),
        "half_extents": half,
        "inv_scale": 1.0 / half,
        "axes": ax,
    }


def _box_vertices(obs):
    """8 corners of an oriented box (viser / gate wireframe order)."""
    c = obs["center"]
    h = obs["half_extents"]
    ax = obs["axes"]
    corners_local = np.array(
        [
            [-h[0], -h[1], -h[2]],
            [h[0], -h[1], -h[2]],
            [h[0], h[1], -h[2]],
            [-h[0], h[1], -h[2]],
            [-h[0], -h[1], h[2]],
            [h[0], -h[1], h[2]],
            [h[0], h[1], h[2]],
            [-h[0], h[1], h[2]],
        ],
        dtype=np.float64,
    )
    return corners_local @ ax.T + c


def _scaled_norm(point, obs):
    local = obs["axes"].T @ (np.asarray(point, dtype=float) - obs["center"])
    scaled = obs["inv_scale"] * local
    if obs["shape"] == "ellipsoid":
        return float(la.norm(scaled))
    if obs["shape"] == "box":
        return float(np.max(np.abs(scaled)))
    raise ValueError(obs["shape"])


def _assert_kp_clear_of_obstacles(obstacles_, n_check: int = 400):
    """Fail fast if the figure-8 keypoint ever enters an obstacle (+ margin)."""
    ts = np.linspace(0.0, total_time, n_check)
    kps = np.asarray(get_kp_pose(ts, init_pose))
    if kps.ndim == 1:
        kps = kps.reshape(1, 3)
    for i, obs in enumerate(obstacles_):
        for t, p in zip(ts, kps):
            if _scaled_norm(p, obs) < 1.0 + _KP_CLEARANCE:
                raise RuntimeError(
                    f"Keypoint path intersects obstacle {i} ({obs['shape']}) "
                    f"at t={t:.2f}, p={p}, scaled_norm={_scaled_norm(p, obs):.3f}"
                )


def _orthonormal_frame(los_u, perp):
    ax = np.column_stack([perp, np.cross(los_u, perp), los_u])
    if abs(la.det(ax)) < 1e-6:
        return np.eye(3)
    ax[:, 0] /= la.norm(ax[:, 0]) + 1e-12
    ax[:, 1] /= la.norm(ax[:, 1]) + 1e-12
    ax[:, 2] /= la.norm(ax[:, 2]) + 1e-12
    return ax


# Chosen so (i) KP path stays outside each body and (ii) nominal chase LoS
# still intersects when |side| < perp extent. Alternating ellipsoid / box.
# Ellipsoids are intentionally larger than boxes so they read clearly in viz.
_ELLIP = (2.05, 1.10, 0.95)
_BOX = (1.45, 0.75, 0.65)
_specs = [
    # (t, side, kind, extents along [perp, binormal, los])
    (2.0, 1.20, "box", _BOX),
    (5.0, 3.35, "ellipsoid", (3.05, 2.10, 4.95)),
    (9.0, -1.35, "ellipsoid", _ELLIP),
    (12.0, -1.20, "box", _BOX),
    (16.5, 1.20, "box", _BOX),
    (22.0, -3.35, "ellipsoid", (2.05, 1.10, 2.45)),
    (27.0, 1.35, "ellipsoid", _ELLIP),
    (32.0, 1.20, "box", _BOX),
    (36.5, -1.20, "box", _BOX),
]

obstacles = []
for t_s, side, kind, extents in _specs:
    center, los_u, perp = _los_anchor(t_s, side=side)
    ax = _orthonormal_frame(los_u, perp)
    if kind == "ellipsoid":
        obstacles.append(_ellipsoid_obstacle(center, semi_axes=extents, axes=ax))
    else:
        obstacles.append(_box_obstacle(center, half_extents=extents, axes=ax))

_assert_kp_clear_of_obstacles(obstacles)

states = [position, velocity, attitude, angular_velocity, fuel, time]
controls = [thrust_force, torque]

# ── Dynamics ─────────────────────────────────────────────────────────────────

mass = 1.0
g_const = -9.18
J_b = jnp.array([1.0, 1.0, 1.0])

q_norm = ox.linalg.Norm(attitude)
attitude_normalized = attitude / q_norm
J_b_inv = 1.0 / J_b
J_b_diag = ox.linalg.Diag(J_b)
all_controls = ox.Concat(thrust_force, torque)

dynamics = {
    "position": velocity,
    "velocity": (1.0 / mass) * ox.spatial.QDCM(attitude_normalized) @ thrust_force
    + np.array([0.0, 0.0, g_const], dtype=np.float64),
    "attitude": 0.5 * ox.spatial.SSMP(angular_velocity) @ attitude_normalized,
    "angular_velocity": ox.linalg.Diag(J_b_inv)
    @ (torque - ox.spatial.SSM(angular_velocity) @ J_b_diag @ angular_velocity),
    "fuel": ox.linalg.Norm(all_controls),
    "time": 1.0,
}


def get_kp_pose_symbolic(t_expr, init_pose_):
    loop_time = 40.0
    loop_radius = 20.0
    t_angle = t_expr / loop_time * (2 * np.pi)
    x_pos = loop_radius * ox.Sin(t_angle)
    y_pos = x_pos * ox.Cos(t_angle)
    z_pos = 0.5 * x_pos * ox.Sin(t_angle)
    return ox.Concat(x_pos, y_pos, z_pos) + init_pose_


def _outside(point, obs):
    """Signed keep-out residual: ``1 ≤ ‖scale·Rᵀ(p−c)‖`` (2- or ∞-norm)."""
    local = obs["axes"].T @ (point - obs["center"])
    scaled = obs["inv_scale"] * local
    if obs["shape"] == "ellipsoid":
        return 1.0 <= ox.linalg.Norm(scaled)
    if obs["shape"] == "box":
        return 1.0 <= ox.linalg.Norm(scaled, ord="inf")
    raise ValueError(obs["shape"])


def _los_clearance_ellipsoid(cam, los, obs):
    """Sufficient LoS-tube clearance vs the scaled unit ball (ellipsoid)."""
    axes_t = obs["axes"].T
    inv = obs["inv_scale"]
    obs_rel = inv * (axes_t @ (obs["center"] - cam))
    los_s = inv * (axes_t @ los)
    los_len = ox.linalg.Norm(los_s) + 1e-12
    ell = (obs_rel.T @ los_s) / los_len
    d_perp = ox.linalg.Norm(ox.spatial.SSM(obs_rel) @ los_s) / los_len
    radius = 1.0 + _LOS_MARGIN
    return ox.Max(d_perp - radius, ell - los_len - radius, -ell - radius)


def _los_clearance_box_exact(cam, los, obs):
    """Exact open-segment vs inflated unit-cube clearance (halfspace clipping).

    In the scaled frame the box is ``Q = [-b, b]³`` with ``b = 1 + margin``.
    Parameterize ``w(α) = w₀ + α δ``, ``α ∈ [0, 1]``, clip against each
    coordinate slab, and form::

        κ = Max(α_enter − α_exit, α_enter − 1, −α_exit)

    Then ``κ ≥ 0`` iff the open segment misses ``int(Q)``
    (see ``cinema_vp_occlusion_shapes.tex``).
    """
    axes_t = obs["axes"].T
    inv = obs["inv_scale"]
    w0 = inv * (axes_t @ (cam - obs["center"]))
    delta = inv * (axes_t @ los)
    b = 1.0 + _LOS_MARGIN

    alpha_lo = []
    alpha_hi = []
    for i in range(3):
        # Tiny bias keeps division defined; when |δ_i| → 0 the asymptotics of
        # Min/Max still encode parallel-outside (clear) vs parallel-inside
        # (unconstrained slab) correctly for SCP trajectories.
        di = delta[i] + _DELTA_EPS
        t0 = (-b - w0[i]) / di
        t1 = (b - w0[i]) / di
        alpha_lo.append(ox.Min(t0, t1))
        alpha_hi.append(ox.Max(t0, t1))

    alpha_enter = ox.Max(*alpha_lo)
    alpha_exit = ox.Min(*alpha_hi)
    return ox.Max(alpha_enter - alpha_exit, alpha_enter - 1.0, -alpha_exit)


def _los_clearance(cam, los, obs):
    """Dispatch: ball residual for ellipsoids; exact clipping for boxes."""
    if obs["shape"] == "ellipsoid":
        return _los_clearance_ellipsoid(cam, los, obs)
    if obs["shape"] == "box":
        return _los_clearance_box_exact(cam, los, obs)
    raise ValueError(obs["shape"])


# ── Constraints ──────────────────────────────────────────────────────────────

constraints = []
for state in states:
    constraints.extend([ox.ctcs(state <= state.max), ox.ctcs(state.min <= state)])

kp_pose_symbolic = get_kp_pose_symbolic(time[0], init_pose)
p_s_s = R_sb @ ox.spatial.QDCM(attitude).T @ (kp_pose_symbolic - position)
vp_constraint = 1e2 * (ox.linalg.Norm(A_cone @ p_s_s, ord=norm_type) - (c.T @ p_s_s))

min_range_constraint = min_range - ox.linalg.Norm(kp_pose_symbolic - position)
max_range_constraint = ox.linalg.Norm(kp_pose_symbolic - position) - max_range

constraints.extend(
    [
        ox.ctcs(vp_constraint <= 0.0, penalty="smooth_relu"),
        ox.ctcs(min_range_constraint <= 0.0),
        ox.ctcs(max_range_constraint <= 0.0),
    ]
)

# Vehicle keep-out (exact shape) + LoS occlusion (ball / exact cube clip).
los = kp_pose_symbolic - position
for obs in obstacles:
    constraints.append(ox.ctcs(_outside(position, obs)))
    los_viol = np.sqrt(2e1) * (-_los_clearance(position, los, obs))
    constraints.append(ox.ctcs(los_viol <= 0.0))

# ── Guesses ──────────────────────────────────────────────────────────────────

velocity_bar = np.zeros((n, 3))
attitude_bar = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
angular_velocity_bar = np.zeros((n, 3))
fuel_bar = np.zeros((n, 1))

time_bar = np.linspace(0.0, total_time, n)
position_bar = np.zeros((n, 3))
b = R_sb @ np.array([0.0, 1.0, 0.0])
for k in range(n):
    kp = get_kp_pose(time_bar[k], init_pose)
    phase = 2.0 * np.pi * time_bar[k] / total_time
    # Wide lateral orbit so the nominal LoS is already clear of the occluders.
    orbit = np.array([-6.0, 6.5 * np.sin(phase + 0.8), 1.5])
    position_bar[k] = kp + orbit
    a = kp - position_bar[k]
    q_xyz = np.cross(b, a)
    q_w = np.sqrt(la.norm(a) ** 2 + la.norm(b) ** 2) + np.dot(a, b)
    q_no_norm = np.hstack((q_w, q_xyz))
    attitude_bar[k] = q_no_norm / la.norm(q_no_norm)

attitude.guess = attitude_bar
angular_velocity.guess = angular_velocity_bar
fuel.guess = fuel_bar
position.guess = position_bar
velocity.guess = np.gradient(position_bar, time_bar, axis=0)

problem = Problem(
    dynamics=dynamics,
    states=states,
    controls=controls,
    time=time,
    constraints=constraints,
    N=n,
    licq_max=1e-12,
    float_dtype="float64",
    algorithm={
        "lam_prox": 1e0,
        "lam_vc": 1e2,
        "ep_tr": 1e-6,
        "k_max": 800,
        "autotuner": ox.ConstantProximalWeight(),
    },
    discretizer=ox.VectorizeDiscretizeLinearize(),
)

_ellipsoids = [o for o in obstacles if o["shape"] == "ellipsoid"]
_boxes = [o for o in obstacles if o["shape"] == "box"]


def _los_clearance_np(cam, kp, obs):
    """NumPy twin of ``_los_clearance`` (``>= 0`` means the segment is clear)."""
    axes_t = obs["axes"].T
    inv = obs["inv_scale"]
    if obs["shape"] == "ellipsoid":
        obs_rel = inv * (axes_t @ (obs["center"] - cam))
        los_s = inv * (axes_t @ (kp - cam))
        los_len = la.norm(los_s) + 1e-12
        ell = obs_rel @ los_s / los_len
        d_perp = la.norm(np.cross(obs_rel, los_s)) / los_len
        radius = 1.0 + _LOS_MARGIN
        return max(d_perp - radius, ell - los_len - radius, -ell - radius)
    w0 = inv * (axes_t @ (cam - obs["center"]))
    delta = inv * (axes_t @ (kp - cam)) + _DELTA_EPS
    b = 1.0 + _LOS_MARGIN
    t0 = (-b - w0) / delta
    t1 = (b - w0) / delta
    alpha_enter = np.max(np.minimum(t0, t1))
    alpha_exit = np.min(np.maximum(t0, t1))
    return max(alpha_enter - alpha_exit, alpha_enter - 1.0, -alpha_exit)


def plot_residuals(results, pdf_path=None):
    """Residuals ``g <= 0``: FOV, ranges, keep-out (worst ellipsoid / worst box), and LoS."""
    traj = results.trajectory
    t = np.asarray(traj["time"], dtype=float).reshape(-1)
    pos = np.asarray(traj["position"], dtype=float)
    att = np.asarray(traj["attitude"], dtype=float)
    kp = keypoint_positions(t, get_kp_pose, init_pose)

    fov = np.zeros(len(t))
    keep_out_ell = np.zeros(len(t))
    keep_out_box = np.zeros(len(t))
    los_occ = np.zeros(len(t))
    for k in range(len(t)):
        p_s = sensor_frame_position(att[k], pos[k], kp[k], R_sb)
        fov[k] = fov_residual(p_s, A_cone, c, norm_type)
        keep_out_ell[k] = max(
            1.0 - _scaled_norm(pos[k], o) for o in obstacles if o["shape"] == "ellipsoid"
        )
        keep_out_box[k] = max(
            1.0 - _scaled_norm(pos[k], o) for o in obstacles if o["shape"] == "box"
        )
        los_occ[k] = max(-_los_clearance_np(pos[k], kp[k], o) for o in obstacles)
    rng = la.norm(kp - pos, axis=1)

    return plot_constraint_residuals(
        results,
        t,
        [
            {"y": fov, "ylabel": r"$g_{\mathrm{FOV}}$"},
            {"y": min_range - rng, "ylabel": r"$g_{r_{\min}}$"},
            {"y": rng - max_range, "ylabel": r"$g_{r_{\max}}$"},
            {"y": keep_out_ell, "ylabel": r"$g_{\mathrm{ellipsoid\ keepout}}$"},
            {"y": keep_out_box, "ylabel": r"$g_{\mathrm{box\ keepout}}$"},
            {"y": los_occ, "ylabel": r"$\max_i\, g_{\mathrm{LoS},i}$"},
        ],
        title="Constraint residuals",
        pdf_path=pdf_path,
    )


plotting_dict = {
    "n_subs": n_subs,
    "alpha_x": alpha_x,
    "alpha_y": alpha_y,
    "R_sb": R_sb,
    "norm_type": norm_type,
    "min_range": min_range,
    "max_range": max_range,
    "relative_vector": True,
    # Structured shapes for the sensor-frame animation (depth-gated).
    "occlusion_shapes": obstacles,
    # Viser ellipsoids (inverse semi-axes convention).
    "obstacles_centers": [o["center"] for o in _ellipsoids],
    "obstacles_radii": [1.0 / o["semi_axes"] for o in _ellipsoids],
    "obstacles_axes": [o["axes"] for o in _ellipsoids],
    # Viser box wireframes (8 corners each).
    "vertices": [_box_vertices(o) for o in _boxes],
}

if __name__ == "__main__":
    problem.initialize()
    results = problem.solve()
    results = problem.post_process()

    traj_time = results.trajectory["time"].flatten()
    target_trajectory = np.asarray(get_kp_pose(traj_time, init_pose))
    plotting_dict["init_poses"] = [target_trajectory]

    results.update(plotting_dict)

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

    plot_residuals(
        results, pdf_path="figures/cinema_vp_occlusion_shapes_exact_residuals.pdf"
    ).show()
    # plot_camera_view(results, plotting_dict).show()
    plot_camera_animation(results, plotting_dict).show()

    traj_server.sleep_forever()
