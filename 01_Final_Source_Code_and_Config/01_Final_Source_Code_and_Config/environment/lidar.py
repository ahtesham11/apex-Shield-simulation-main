"""
24-beam spherical LiDAR raycast against spherical obstacles.

d_i = min{d : ||p + d*b̂_i - p_obs,j|| <= r_j} ∧ d_max
d_max = 20 m
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from environment.obstacles import ObstacleField, WORLD_SIZE

NUM_BEAMS = 24
D_MAX = 20.0

# Precompute uniformly distributed unit directions (Fibonacci sphere)
_BEAM_DIRECTIONS: np.ndarray | None = None


def beam_directions() -> np.ndarray:
    """Return (24, 3) unit vectors on the sphere."""
    global _BEAM_DIRECTIONS
    if _BEAM_DIRECTIONS is not None:
        return _BEAM_DIRECTIONS

    n = NUM_BEAMS
    dirs = np.zeros((n, 3), dtype=np.float64)
    golden = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(n):
        z = 1.0 - 2.0 * (i + 0.5) / n
        r = np.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        dirs[i] = [r * np.cos(theta), r * np.sin(theta), z]
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    _BEAM_DIRECTIONS = dirs / np.maximum(norms, 1e-9)
    return _BEAM_DIRECTIONS


def _ray_sphere_hit(
    origin: np.ndarray, direction: np.ndarray, center: np.ndarray, radius: float
) -> float | None:
    """Smallest positive hit distance along ray, or None."""
    oc = origin - center
    b = 2.0 * float(np.dot(direction, oc))
    c = float(np.dot(oc, oc) - radius * radius)
    disc = b * b - 4.0 * c
    if disc < 0.0:
        return None
    sqrt_d = np.sqrt(disc)
    t1 = (-b - sqrt_d) * 0.5
    t2 = (-b + sqrt_d) * 0.5
    hits = [t for t in (t1, t2) if t > 1e-6]
    if not hits:
        return None
    return float(min(hits))


def _ray_box_hit(origin: np.ndarray, direction: np.ndarray) -> float | None:
    """Intersect axis-aligned world box [0, WORLD_SIZE]."""
    t_min = 0.0
    t_max = D_MAX
    for i in range(3):
        if abs(direction[i]) < 1e-9:
            if origin[i] < 0.0 or origin[i] > WORLD_SIZE[i]:
                return None
            continue
        t1 = (0.0 - origin[i]) / direction[i]
        t2 = (WORLD_SIZE[i] - origin[i]) / direction[i]
        t_enter = min(t1, t2)
        t_exit = max(t1, t2)
        t_min = max(t_min, t_enter)
        t_max = min(t_max, t_exit)
        if t_min > t_max:
            return None
    if t_min > 1e-6:
        return float(t_min)
    if t_exit > 1e-6:
        return float(t_exit)
    return None


def cast_rays(
    position: np.ndarray,
    field: ObstacleField,
    t: float | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cast all beams.

    Returns
    -------
    distances : (24,) in [0, d_max]
    endpoints : (24, 3) hit points
    """
    t = field.time if t is None else t
    dirs = beam_directions()
    centers, radii = field.centers_and_radii(t)
    best = np.full(NUM_BEAMS, D_MAX, dtype=np.float64)

    if len(radii):
        oc = position[None, :] - centers  # (N, 3)
        b = 2.0 * dirs @ oc.T  # (24, N)
        c = np.sum(oc * oc, axis=1) - radii * radii  # (N,)
        disc = b * b - 4.0 * c[None, :]
        sqrt_d = np.sqrt(np.maximum(disc, 0.0))
        t1 = (-b - sqrt_d) * 0.5
        t2 = (-b + sqrt_d) * 0.5
        hit = np.where(t1 > 1e-6, t1, np.where(t2 > 1e-6, t2, np.inf))
        hit = np.where(disc < 0.0, np.inf, hit)
        best = np.minimum(best, hit.min(axis=1))

    # world walls: exit distance of the ray from the axis-aligned world box
    with np.errstate(divide="ignore", invalid="ignore"):
        t_axis = np.where(
            dirs > 1e-9,
            (WORLD_SIZE[None, :] - position[None, :]) / dirs,
            np.where(dirs < -1e-9, (0.0 - position[None, :]) / dirs, np.inf),
        )
    best = np.minimum(best, t_axis.min(axis=1))

    distances = best
    endpoints = position[None, :] + dirs * distances[:, None]
    return distances, endpoints

def observation_distances(position: np.ndarray, field: ObstacleField) -> np.ndarray:
    """Normalized LiDAR channels for 33-dim observation (24 values in [0,1])."""
    d, _ = cast_rays(position, field)
    return (d / D_MAX).astype(np.float64)


def nearest_beam_indices(distances: np.ndarray, k: int = 8) -> np.ndarray:
    """Indices of k closest beams (for visualization)."""
    k = min(k, len(distances))
    return np.argsort(distances)[:k]


if __name__ == "__main__":
    from environment.obstacles import create_default_field

    field = create_default_field()
    p = np.array([2.0, 2.0, 2.0])
    d, ep = cast_rays(p, field)
    print(f"Beams: {len(d)}, min={d.min():.2f}m max={d.max():.2f}m mean={d.mean():.2f}m")
    print(f"Normalized obs shape: {observation_distances(p, field).shape}")
