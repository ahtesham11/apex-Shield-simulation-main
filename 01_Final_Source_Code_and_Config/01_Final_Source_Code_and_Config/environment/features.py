"""
Feature extraction pipeline: kinematic + LiDAR + physics prior → observation vector.

st ∈ R^33 = 9 kinematic + 24 LiDAR (policy input)
Physics prior used by APEX-NAV hybrid (APF force, IIFDS flow, goal bearing)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environment.lidar import NUM_BEAMS
from environment.uav_env import UAVEnv
from physics.apf import APFController, default_apf
from physics.iifds import IIFDSController, default_iifds


@dataclass
class FeatureBundle:
    kinematic: np.ndarray  # (9,)
    lidar: np.ndarray  # (24,) normalized [0,1]
    physics_prior: np.ndarray  # (9,) APF(3) + IIFDS(3) + goal_unit(3)
    observation: np.ndarray  # (33,) network input
    labels: list

    @property
    def prior_dim(self) -> int:
        return len(self.physics_prior)


def extract_features(
    env: UAVEnv,
    apf: APFController | None = None,
    iifds: IIFDSController | None = None,
) -> FeatureBundle:
    obs = env.get_observation()
    kin = obs[0:9].copy()
    lidar = obs[9 : 9 + NUM_BEAMS].copy()

    apf = apf or default_apf()
    iifds = iifds or default_iifds()
    p = env.position()
    field = env.obstacle_field

    f_apf = apf.total_force(p, field)
    v_iifds = iifds.modulated_velocity(p, field)
    to_goal = env.goal - p
    dg = np.linalg.norm(to_goal)
    u_goal = to_goal / dg if dg > 1e-6 else np.zeros(3)

    def _norm3(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else np.zeros(3)

    physics_prior = np.concatenate([_norm3(f_apf), _norm3(v_iifds), u_goal])

    return FeatureBundle(
        kinematic=kin,
        lidar=lidar,
        physics_prior=physics_prior,
        observation=obs,
        labels=[
            "px", "py", "pz", "vx", "vy", "vz", "φ", "θ", "ψ",
            *[f"L{i}" for i in range(NUM_BEAMS)],
        ],
    )
