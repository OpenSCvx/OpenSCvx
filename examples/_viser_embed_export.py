"""Export Viser scenes for static embedding (animated ``.viser`` recordings).

Follows the Viser embedded visualizations workflow:
https://viser.studio/main/embedded_visualizations/

Typical follow-up (once per machine / CI image):

1. Build the client bundle::

       viser-build-client --out-dir docs/assets/viser-client

2. Serve ``docs/assets/`` (or your site root) over HTTP and open::

       .../viser-client/?playbackPath=.../viser-recordings/<name>.viser

3. Embed with an ``<iframe>`` pointing at that URL (e.g. on GitHub Pages).

The ``.viser`` file is binary; keep recordings out of hot paths if they grow large.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np


def repo_root_containing_pyproject(start: Path | None = None) -> Path:
    """Walk upward from ``start`` (or cwd) until ``pyproject.toml`` is found."""
    p = (start or Path.cwd()).resolve()
    for _ in range(12):
        if (p / "pyproject.toml").exists():
            return p
        if p == p.parent:
            break
        p = p.parent
    return Path.cwd().resolve()


def parse_export_viser_path(
    argv: list[str] | None = None,
    *,
    default_output: Path | None = None,
) -> Path | None:
    """If ``--export-viser [PATH]`` is present in ``argv``, return output ``.viser`` path.

    If the flag is given without ``PATH``, ``default_output`` must be provided.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        i = argv.index("--export-viser")
    except ValueError:
        return None
    if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
        return Path(argv[i + 1]).expanduser().resolve()
    if default_output is None:
        raise SystemExit(
            "Usage: --export-viser [PATH]\n"
            "When PATH is omitted, this script must set default_output=... explicitly."
        )
    return default_output.expanduser().resolve()


def set_initial_camera_look_at_trajectory(
    server,
    positions: np.ndarray,
    *,
    eye_offset: tuple[float, float, float] | np.ndarray | None = None,
    front_world_axis: int | None = None,
    front_from_positive: bool = False,
) -> None:
    """Configure ``server.initial_camera`` from a (N, 3) trajectory (before serialize).

    Args:
        positions: Sample positions, shape ``(N, 3)``.
        eye_offset: When ``front_world_axis`` is ``None``, camera eye is
            ``mean(positions) + eye_offset`` (default matches the original desk-arm
            oblique view: ``(-0.65, 0.95, 0.5)``).
        front_world_axis: If ``0``, ``1``, or ``2``, place the eye along that world
            axis on the **negative** side (default) or **positive** side (if
            ``front_from_positive``), at a distance scaled by the **largest span in the
            two axes perpendicular** to ``front_world_axis``. Pick an axis **perpendicular**
            to the dominant motion for a face-on shot (e.g. motion along **Y** → ``0``
            gives **±X** side cameras).
        front_from_positive: When ``True`` with ``front_world_axis`` set, place the eye
            on the **positive** side of that axis (180°/opposite horizontal view vs
            ``front_from_positive=False``).
    """
    pts = np.asarray(positions, dtype=np.float64)
    center = np.mean(pts, axis=0)
    if front_world_axis is not None:
        ax = int(front_world_axis) % 3
        span = np.ptp(pts, axis=0).astype(np.float64) + 1e-6
        in_plane = max(float(span[i]) for i in range(3) if i != ax)
        dist = 0.30 + 0.55 * in_plane
        dist = min(dist, 0.88)
        offset = np.zeros(3, dtype=np.float64)
        sign = 1.0 if front_from_positive else -1.0
        offset[ax] = sign * dist
        offset[2] = 0.22 + 0.42 * float(span[2])
        other = (ax + 1) % 3
        if other != 2:
            offset[other] = 0.04 * float(span[other])
    else:
        if eye_offset is None:
            eye_offset = (-0.65, 0.95, 0.5)
        offset = np.asarray(eye_offset, dtype=np.float64).reshape(3)
    eye = center + offset
    server.initial_camera.position = tuple(float(x) for x in eye)
    server.initial_camera.look_at = tuple(float(x) for x in center)
    server.initial_camera.up = (0.0, 0.0, 1.0)


def keyframe_indices(n_frames: int, max_keyframes: int) -> np.ndarray:
    """Trajectory indices recorded as keyframes (keyframe ``k`` plays at ``k / fps`` seconds)."""
    n_frames = int(n_frames)
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    if n_frames <= max_keyframes:
        return np.arange(n_frames, dtype=int)
    return np.linspace(0, n_frames - 1, max_keyframes, dtype=int)


def _quat_wxyz_to_dcm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _fibonacci_sphere(n: int) -> np.ndarray:
    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    r = np.sqrt(1.0 - z * z)
    phi = np.pi * (3.0 - np.sqrt(5.0)) * k
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


_SPHERE_SAMPLES = _fibonacci_sphere(160)


def _convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    """Counter-clockwise convex hull (Andrew's monotone chain) of ``(M, 2)`` points."""
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2:
                a, b = out[-1] - out[-2], p - out[-2]
                if a[0] * b[1] - a[1] * b[0] > 0:
                    break
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(pts) + half(pts[::-1]))


def thin_trajectory(results, max_samples: int = 800) -> None:
    """Uniformly subsample ``results.trajectory`` in place (keeps both endpoints).

    Recordings resend each animated trail's points at every keyframe, so a dense
    propagated trajectory makes the ``.viser`` file needlessly large.
    """
    n = len(np.asarray(results.trajectory["time"]))
    keep = np.unique(np.linspace(0, n - 1, min(n, max_samples)).astype(int))
    results.trajectory = {k: np.asarray(v)[keep] for k, v in results.trajectory.items()}


def export_sensor_pip_json(
    output_path: str | Path,
    cameras: list[dict],
    *,
    n_frames: int,
    fps: float = 24.0,
    max_keyframes: int = 80,
) -> Path:
    """Write picture-in-picture camera views to pair with a ``.viser`` recording.

    ``viser-client/embed.html?pip=<this file>`` draws one inset per camera over the
    3D viewer, synced to the player's clock. Pass the same ``n_frames`` / ``fps`` /
    ``max_keyframes`` as :func:`export_animated_viser_recording` so inset frame ``k``
    lines up with recording keyframe ``k``.

    Each camera dict holds ``label``, ``color`` (RGB 0-255), ``positions`` (N, 3),
    ``attitudes`` (N, 4, wxyz body-to-world), ``R_sb`` (body-to-sensor; boresight is
    sensor +z), ``fov`` (image-plane half-width of the FOV, ``tan(half-angle)``), and
    ``targets``: a list of ``{"label", "color", "positions" (N, 3) or (3,)}``.
    Targets are stored in normalized image coordinates ``(x/z, y/z)``, or ``null``
    when behind the camera. A target with ``"shape": L`` (``(3, 3)`` or ``(N, 3, 3)``)
    is the ellipsoid ``{p + L v : |v| <= 1}`` and also gets its image-plane outline
    (the convex hull of projected surface samples), or ``null`` when any of it is
    behind the camera.
    """
    import json

    idx = keyframe_indices(n_frames, max_keyframes)
    out_cams = []
    for cam in cameras:
        pos = np.asarray(cam["positions"], dtype=np.float64)
        att = np.asarray(cam["attitudes"], dtype=np.float64)
        R_sb = np.asarray(cam["R_sb"], dtype=np.float64)
        targets = []
        for tgt in cam["targets"]:
            tp = np.asarray(tgt["positions"], dtype=np.float64)
            shape = None if tgt.get("shape") is None else np.asarray(tgt["shape"], np.float64)
            uv, outline = [], []
            for fi in idx:
                p_world = tp if tp.ndim == 1 else tp[fi]
                R_ws = R_sb @ _quat_wxyz_to_dcm(att[fi]).T  # world -> sensor
                p_s = R_ws @ (p_world - pos[fi])
                uv.append(
                    None
                    if p_s[2] <= 1e-6
                    else [round(float(p_s[0] / p_s[2]), 5), round(float(p_s[1] / p_s[2]), 5)]
                )
                if shape is not None:
                    L = shape if shape.ndim == 2 else shape[fi]
                    surf = p_s + _SPHERE_SAMPLES @ (R_ws @ L).T
                    if np.any(surf[:, 2] <= 1e-6):
                        outline.append(None)
                    else:
                        hull = _convex_hull_2d(surf[:, :2] / surf[:, 2:3])
                        outline.append([round(float(c), 4) for c in hull.reshape(-1)])
            entry = {"label": tgt["label"], "color": list(tgt["color"]), "uv": uv}
            if shape is not None:
                entry["outline"] = outline
            targets.append(entry)
        out_cams.append(
            {
                "label": cam["label"],
                "color": list(cam["color"]),
                "fov": float(cam["fov"]),
                "targets": targets,
            }
        )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fps": float(fps), "frames": len(idx), "cameras": out_cams}))
    return path


def export_animated_viser_recording(
    server,
    *,
    step_frame: Callable[[int], None],
    n_frames: int,
    output_path: str | Path,
    fps: float = 24.0,
    max_keyframes: int = 80,
) -> Path:
    """Serialize an animation: ``step_frame(i)`` then ``insert_sleep`` for each keyframe.

    Args:
        server: Active ``ViserServer`` with scene nodes already attached.
        step_frame: Callback that updates the scene for trajectory index ``i``
            (same convention as ``AnimatedServerHandle.step``).
        n_frames: Number of trajectory samples (last index ``n_frames - 1``).
        output_path: Destination ``.viser`` file.
        fps: Frames per second for sleep spacing between keyframes.
        max_keyframes: Uniformly subsample indices if ``n_frames`` exceeds this cap.
            For rigid meshes, prefer updating ``MeshHandle.position`` / ``.wxyz`` each
            frame instead of rewriting ``.vertices`` so recordings stay small even at
            higher keyframe counts.
    """
    frame_indices = keyframe_indices(n_frames, max_keyframes)
    serializer = server.get_scene_serializer()
    dt = 1.0 / float(fps)
    for fi in frame_indices:
        step_frame(int(fi))
        serializer.insert_sleep(dt)
    data = serializer.serialize()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def default_recording_path(name: str) -> Path:
    """``docs/assets/viser-recordings/<name>.viser`` under the repo root."""
    return repo_root_containing_pyproject(Path(__file__).parent) / (
        f"docs/assets/viser-recordings/{name}.viser"
    )


def export_handle_and_exit(
    handle,
    output_path: str | Path,
    *,
    fps: float = 24.0,
    max_keyframes: int = 80,
) -> None:
    """Record an ``AnimatedServerHandle`` (``.server`` / ``.step`` / ``.n_frames``) and exit."""
    saved = export_animated_viser_recording(
        handle.server,
        step_frame=handle.step,
        n_frames=handle.n_frames,
        output_path=output_path,
        fps=fps,
        max_keyframes=max_keyframes,
    )
    print_viser_embed_followup(saved)
    raise SystemExit(0)


def print_viser_embed_followup(saved: Path) -> None:
    """Print the usual next steps after writing a ``.viser`` file."""
    rel = saved.name
    print()
    print(f"Wrote Viser recording: {saved}")
    print("Next steps (see https://viser.studio/main/embedded_visualizations/):")
    print(
        "  1) If the repo does not include docs/assets/viser-client/: run\n"
        "       viser-build-client --out-dir docs/assets/viser-client\n"
        "     then commit that directory so static hosting and clones work without Viser."
    )
    print(
        "  2) Serve the docs assets tree, then open e.g.\n"
        f"       .../viser-client/?playbackPath=.../viser-recordings/{rel}"
    )
    print("  3) Embed that URL in an <iframe> on your docs site.")
    print()
