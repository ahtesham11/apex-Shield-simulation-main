"""
Static and dynamic spherical obstacles for the APEX-NAV UAV simulation.

World: 20 m × 20 m × 10 m
Static: 6–8 spheres, radius 0.5–1.5 m
Dynamic: 2–3 spheres, sinusoidal motion
  p_obs(t) = p_obs0 + A * sin(ω t + φ) * direction
  A = 2.0 m, ω = 0.5 rad/s
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

WORLD_SIZE = np.array([20.0, 20.0, 10.0], dtype=np.float64)
# The paper reports ~13.9 m mean path length, so the start zone [1,3]^3 and the goal are
# placed ~12.5 m apart (straight line from the zone centre), leaving room for detours.
GOAL_POSITION = np.array([10.5, 10.5, 5.5], dtype=np.float64)
START_LO = np.array([1.0, 1.0, 1.0], dtype=np.float64)
START_HI = np.array([3.0, 3.0, 3.0], dtype=np.float64)
START_CENTER = 0.5 * (START_LO + START_HI)
COLLISION_MARGIN = 0.3  # added to obstacle radius for UAV center collision

# Dynamic obstacle motion (paper)
DYNAMIC_AMPLITUDE = 2.0
DYNAMIC_OMEGA = 0.5


@dataclass
class SphereObstacle:
    """Base spherical obstacle."""

    center0: np.ndarray
    radius: float
    is_dynamic: bool = False
    direction: np.ndarray = field(default_factory=lambda: np.zeros(3))
    phase: float = 0.0

    def position_at(self, t: float) -> np.ndarray:
        if not self.is_dynamic:
            return self.center0.copy()
        offset = (
            DYNAMIC_AMPLITUDE
            * np.sin(DYNAMIC_OMEGA * t + self.phase)
            * _unit(self.direction)
        )
        return self.center0 + offset

    def distance_to_point(self, p: np.ndarray, t: float = 0.0) -> float:
        """Center-to-surface distance (negative if inside sphere)."""
        c = self.position_at(t)
        return float(np.linalg.norm(p - c) - self.radius)


@dataclass
class ObstacleField:
    """Collection of static and dynamic obstacles with collision queries."""

    static: List[SphereObstacle] = field(default_factory=list)
    dynamic: List[SphereObstacle] = field(default_factory=list)
    time: float = 0.0

    @property
    def all_obstacles(self) -> List[SphereObstacle]:
        return self.static + self.dynamic

    def centers_and_radii(self, t: float | None = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return (N,3) centers and (N,) radii at time t."""
        t = self.time if t is None else t
        obs = self.all_obstacles
        centers = np.array([o.position_at(t) for o in obs], dtype=np.float64)
        radii = np.array([o.radius for o in obs], dtype=np.float64)
        return centers, radii

    def advance(self, dt: float) -> None:
        self.time += dt

    def min_distance_to_surface(self, p: np.ndarray, t: float | None = None) -> float:
        """Minimum distance from point p to any obstacle surface."""
        t = self.time if t is None else t
        if not self.all_obstacles:
            return np.inf
        dists = [o.distance_to_point(p, t) for o in self.all_obstacles]
        return float(min(dists))

    def check_collision(self, p: np.ndarray, t: float | None = None) -> bool:
        """UAV center collides if within radius + safety margin."""
        t = self.time if t is None else t
        for obs in self.all_obstacles:
            c = obs.position_at(t)
            if np.linalg.norm(p - c) <= obs.radius + COLLISION_MARGIN:
                return True
        return False

    def nearest_obstacle(
        self, p: np.ndarray, t: float | None = None
    ) -> Tuple[int, float, np.ndarray]:
        """Index, surface distance, center of nearest obstacle."""
        t = self.time if t is None else t
        best_i, best_d, best_c = -1, np.inf, np.zeros(3)
        for i, obs in enumerate(self.all_obstacles):
            c = obs.position_at(t)
            d = float(np.linalg.norm(p - c) - obs.radius)
            if d < best_d:
                best_d, best_i, best_c = d, i, c
        return best_i, best_d, best_c


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.array([1.0, 0.0, 0.0])
    return v / n


def _clamp_inside_world(p: np.ndarray, margin: float = 0.5) -> np.ndarray:
    lo = margin
    hi = WORLD_SIZE - margin
    return np.clip(p, lo, hi)


def create_default_field(seed: int | None = 42) -> ObstacleField:
    """
    Build 7 static + 3 dynamic obstacles with reproducible layout.
    Positions chosen to leave navigable corridors toward goal [17,17,7].
    """
    rng = np.random.default_rng(seed)

    # Hand-tuned static layout (7 spheres) + small jitter for variety on re-seed
    static_specs = [
        ([5.8, 5.8, 3.6], 1.5),  # APF trap on the direct start→goal line
        ([4.0, 8.0, 3.5], 1.0),
        ([8.0, 4.5, 3.0], 1.0),
        ([8.2, 8.8, 5.6], 1.2),
        ([12.5, 8.0, 5.0], 1.0),
        ([8.5, 12.5, 6.5], 0.9),
        ([6.5, 5.0, 6.0], 0.8),
    ]

    static: List[SphereObstacle] = []
    for center, radius in static_specs:
        c = np.array(center, dtype=np.float64)
        if seed is not None:
            c = c + rng.uniform(-0.3, 0.3, size=3)
        c = _clamp_inside_world(c)
        static.append(
            SphereObstacle(center0=c, radius=float(radius), is_dynamic=False)
        )

    dynamic_specs = [
        ([8.0, 6.5, 4.0], 0.9, [1.0, 0.0, 0.0], 0.0),
        ([6.0, 9.5, 4.5], 1.0, [0.0, 1.0, 0.0], np.pi / 3),
        ([11.5, 6.0, 4.0], 0.8, [0.7, 0.7, 0.0], np.pi / 2),
    ]

    dynamic: List[SphereObstacle] = []
    for center, radius, direction, phase in dynamic_specs:
        c = np.array(center, dtype=np.float64)
        dynamic.append(
            SphereObstacle(
                center0=c,
                radius=float(radius),
                is_dynamic=True,
                direction=np.array(direction, dtype=np.float64),
                phase=float(phase),
            )
        )

    return ObstacleField(static=static, dynamic=dynamic, time=0.0)


def _swept_clearance(obs: SphereObstacle, p: np.ndarray) -> float:
    """Smallest surface distance from p over the obstacle's whole motion range."""
    if not obs.is_dynamic:
        return float(np.linalg.norm(p - obs.center0) - obs.radius)
    ts = np.linspace(0.0, 2.0 * np.pi / DYNAMIC_OMEGA, 40)
    return min(obs.distance_to_point(p, float(t)) for t in ts)


def create_random_field(rng: np.random.Generator) -> ObstacleField:
    """
    Random layout for training/benchmarking: 6-8 static (r 0.5-1.5 m) and 2-3 dynamic
    obstacles. The start zone and goal always keep a clear margin so every episode is solvable.
    """
    line = GOAL_POSITION - START_CENTER
    n_static = int(rng.integers(6, 9))
    n_dynamic = int(rng.integers(2, 4))
    n_near_line = 3
    lo, hi = np.array([2.5, 2.5, 1.5]), np.array([14.0, 14.0, 8.5])

    def sample_center(near_line: bool) -> np.ndarray:
        if near_line:
            frac = rng.uniform(0.2, 0.8)
            return START_CENTER + frac * line + rng.normal(0.0, 1.0, size=3)
        return rng.uniform(lo, hi)

    def valid(obs: SphereObstacle) -> bool:
        if np.any(obs.center0 < 1.0) or np.any(obs.center0 > WORLD_SIZE - 1.0):
            return False
        if _swept_clearance(obs, GOAL_POSITION) < 1.5:
            return False
        corners = [
            np.array([x, y, z])
            for x in (START_LO[0], START_HI[0])
            for y in (START_LO[1], START_HI[1])
            for z in (START_LO[2], START_HI[2])
        ] + [START_CENTER]
        return all(_swept_clearance(obs, c) >= 1.2 for c in corners)

    static: List[SphereObstacle] = []
    while len(static) < n_static:
        obs = SphereObstacle(
            center0=sample_center(len(static) < n_near_line), radius=float(rng.uniform(0.5, 1.5))
        )
        if valid(obs):
            static.append(obs)

    dynamic: List[SphereObstacle] = []
    while len(dynamic) < n_dynamic:
        obs = SphereObstacle(
            center0=sample_center(len(dynamic) == 0),
            radius=float(rng.uniform(0.6, 1.0)),
            is_dynamic=True,
            direction=_unit(rng.normal(size=3) * np.array([1.0, 1.0, 0.3])),
            phase=float(rng.uniform(0.0, 2.0 * np.pi)),
        )
        if valid(obs):
            dynamic.append(obs)

    return ObstacleField(static=static, dynamic=dynamic, time=0.0)


def sample_free_start(rng: np.random.Generator, field: ObstacleField) -> np.ndarray:
    """Random start in the [1,3]^3 zone with a safe clearance from every obstacle."""
    for _ in range(200):
        p = rng.uniform(START_LO, START_HI)
        if field.min_distance_to_surface(p) > 1.0:
            return p.astype(np.float64)
    return START_CENTER.copy()


if __name__ == "__main__":
    field = create_default_field()
    t = 0.0
    p0 = field.dynamic[0].position_at(t)
    p1 = field.dynamic[0].position_at(np.pi / (2.0 * DYNAMIC_OMEGA))
    print(f"Static obstacles: {len(field.static)}")
    print(f"Dynamic obstacles: {len(field.dynamic)}")
    print(f"Dynamic displacement (half period): {np.linalg.norm(p1 - p0):.2f} m")
    print(f"Collision at static center: {field.check_collision(field.static[0].center0)}")
    print(f"Free at [2,2,2]: {not field.check_collision(np.array([2.0, 2.0, 2.0]))}")
