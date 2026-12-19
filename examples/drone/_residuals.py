"""Constraint-residual plots (white ``simple_white`` template) for the cinema examples.

Every residual is reported as ``g`` with the convention ``g <= 0`` is feasible, so each
panel shows the propagated (dense) history, the SCP node values, and the ``g = 0`` line.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.linalg as la
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from openscvx.plotting.publication import (
    apply_latin_modern_to_axis,
    latin_modern_fontproperties,
    publication_trace_colors,
)


def quat_to_dcm(q) -> np.ndarray:
    """Body-to-inertial DCM from a ``[w, x, y, z]`` quaternion (matches ``ox.spatial.QDCM``)."""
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


def sensor_frame_position(att, pos, kp, R_sb) -> np.ndarray:
    """Keypoint position in the sensor frame, ``R_sb C_BIᵀ (kp − pos)``."""
    return np.asarray(R_sb, dtype=float) @ quat_to_dcm(att).T @ (kp - pos)


def keypoint_positions(t: np.ndarray, kp_fn, init_pose) -> np.ndarray:
    kp = np.asarray(kp_fn(t, init_pose), dtype=float)
    return kp.reshape(1, -1) if kp.ndim == 1 else kp


def p_norm(v, p) -> float:
    """``‖v‖_p`` for ``p`` a number or ``"inf"``."""
    return float(la.norm(v, ord=np.inf if p == "inf" else float(p)))


def fov_residual(p_s, A, c, norm_type) -> float:
    """``‖A p_s‖_p − cᵀ p_s`` (viewcone, ≤ 0 inside)."""
    return p_norm(np.asarray(A, dtype=float) @ p_s, norm_type) - float(np.asarray(c) @ p_s)


def max_violation(panel: dict) -> float:
    """Largest amount a panel's ``y`` exceeds its ``bound`` (0 if never exceeded)."""
    y = np.asarray(panel["y"], dtype=float)
    return float(max(0.0, np.max(y) - float(panel.get("bound", 0.0))))


def _violation_label(panel: dict) -> str:
    v = max_violation(panel)
    return "max viol. 0 (feasible)" if v == 0.0 else f"max viol. {v:.3g}"


def report_max_violations(panels: list[dict], title: str) -> None:
    print(f"[residuals] {title}")
    for panel in panels:
        print(f"  {panel['ylabel']:<45s} {_violation_label(panel)}")


def save_constraint_residuals_pdf(
    results,
    t: np.ndarray,
    panels: list[dict],
    path,
    *,
    title: str,
    ncols: int = 3,
) -> Path:
    """Matplotlib PDF twin of :func:`plot_constraint_residuals` (no kaleido needed)."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    t = np.asarray(t, dtype=float).reshape(-1)
    t_nodes = np.asarray(results.nodes["time"], dtype=float).reshape(-1)
    colors = publication_trace_colors()
    lm_fp = latin_modern_fontproperties()

    ncols = min(ncols, len(panels))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.9 * nrows), squeeze=False)
    for k, panel in enumerate(panels):
        ax = axes[k // ncols][k % ncols]
        y = np.asarray(panel["y"], dtype=float).reshape(-1)
        bound = float(panel.get("bound", 0.0))
        idx = np.clip(np.searchsorted(t, t_nodes, side="left"), 0, len(y) - 1)
        ax.plot(t, y, color=colors["trajectory"], linewidth=1.6, label="Propagated")
        ax.plot(
            t_nodes,
            y[idx],
            linestyle="None",
            marker="o",
            markersize=4,
            color=colors["nodes"],
            label="Nodes",
        )
        ax.axhline(
            bound,
            color=colors["bounds"],
            linewidth=1.2,
            linestyle="--",
            label=panel.get("bound_name", r"$0$"),
        )
        ax.set_xlabel(r"$t\,\mathrm{(s)}$")
        ax.set_ylabel(panel["ylabel"])
        ax.set_title(_violation_label(panel), fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        apply_latin_modern_to_axis(ax, lm_fp)
        if k == 0:
            leg = ax.legend(loc="best", frameon=False, fontsize=8, prop=lm_fp)
            if lm_fp is not None and leg is not None:
                for text in leg.get_texts():
                    text.set_fontproperties(lm_fp)
    for k in range(len(panels), nrows * ncols):
        axes[k // ncols][k % ncols].set_visible(False)

    fig.suptitle(title, fontproperties=lm_fp)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, format="pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[plot] Saved figure to {out.resolve()}")
    return out


def plot_constraint_residuals(
    results,
    t: np.ndarray,
    panels: list[dict],
    *,
    title: str,
    ncols: int = 3,
    panel_height: int = 340,
    panel_width: int = 360,
    pdf_path=None,
) -> go.Figure:
    """Grid of residual panels on the white template.

    Each panel is a dict with ``y`` (propagated values at ``t``), ``ylabel`` and optional
    ``bound`` / ``bound_name`` (default ``0`` / ``$0$``). With ``pdf_path`` the same panels
    are also written to a matplotlib PDF.
    """
    if pdf_path is not None:
        save_constraint_residuals_pdf(results, t, panels, pdf_path, title=title, ncols=ncols)
    t = np.asarray(t, dtype=float).reshape(-1)
    t_nodes = np.asarray(results.nodes["time"], dtype=float).reshape(-1)
    colors = publication_trace_colors()

    nrows = int(np.ceil(len(panels) / ncols))
    ncols = min(ncols, len(panels))
    report_max_violations(panels, title)
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=[_violation_label(p) for p in panels],
        horizontal_spacing=0.09,
        vertical_spacing=0.16 if nrows > 1 else 0.0,
    )
    for k, panel in enumerate(panels):
        row, col = divmod(k, ncols)
        row, col = row + 1, col + 1
        y = np.asarray(panel["y"], dtype=float).reshape(-1)
        bound = float(panel.get("bound", 0.0))
        bound_name = panel.get("bound_name", r"$0$")
        first = k == 0
        idx = np.clip(np.searchsorted(t, t_nodes, side="left"), 0, len(y) - 1)
        fig.add_trace(
            go.Scatter(
                x=t,
                y=y,
                mode="lines",
                name="Propagated",
                showlegend=first,
                legendgroup="propagated",
                line={"color": colors["trajectory"], "width": 2},
            ),
            row=row,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=t_nodes,
                y=y[idx],
                mode="markers",
                name="Nodes",
                showlegend=first,
                legendgroup="nodes",
                marker={"color": colors["nodes"], "size": 6},
            ),
            row=row,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=[t[0], t[-1]],
                y=[bound, bound],
                mode="lines",
                name=bound_name if first else None,
                showlegend=first,
                legendgroup="bound",
                line={"color": colors["bounds"], "width": 1.5, "dash": "dash"},
            ),
            row=row,
            col=col,
        )
        fig.update_yaxes(title_text=panel["ylabel"], row=row, col=col)
        fig.update_xaxes(title_text=r"$t\,\mathrm{(s)}$", row=row, col=col)

    fig.update_layout(
        title_text=title,
        template="simple_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        width=panel_width * ncols + 80,
        height=panel_height * nrows + 120,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0 + 0.05 / nrows, "x": 0.0},
        margin={"l": 60, "r": 30, "t": 90, "b": 50},
    )
    return fig
