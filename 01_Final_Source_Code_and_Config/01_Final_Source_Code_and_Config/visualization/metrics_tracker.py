"""Track live success rate and path length from simulation episodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class MethodMetrics:
    successes: int = 0
    episodes: int = 0
    paths: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    step_samples: List[int] = field(default_factory=list)
    latencies_ms: List[float] = field(default_factory=list)  # measured act() time per control step

    @property
    def success_rate(self) -> float:
        if self.episodes == 0:
            return 0.0
        return 100.0 * self.successes / self.episodes

    @property
    def mean_path(self) -> float:
        if not self.paths:
            return 0.0
        return float(np.mean(self.paths))

    @property
    def mean_reward(self) -> float:
        if not self.rewards:
            return 0.0
        return float(np.mean(self.rewards))

    @property
    def mean_latency_ms(self) -> float:
        return float(np.mean(self.latencies_ms)) if self.latencies_ms else 0.0

    def latency_percentile(self, q: float) -> float:
        return float(np.percentile(self.latencies_ms, q)) if self.latencies_ms else 0.0

@dataclass
class MetricsTracker:
    methods: Dict[str, MethodMetrics] = field(default_factory=dict)

    def record(
        self,
        method: str,
        success: bool,
        path_length: float,
        reward: float,
        steps: int,
        latencies_ms: List[float] | None = None,
    ) -> None:
        if method not in self.methods:
            self.methods[method] = MethodMetrics()
        m = self.methods[method]
        m.episodes += 1
        if success:
            m.successes += 1
        m.paths.append(path_length)
        m.rewards.append(reward)
        m.step_samples.append(steps)
        if latencies_ms:
            m.latencies_ms.extend(latencies_ms)

    def get(self, method: str) -> MethodMetrics:
        if method not in self.methods:
            self.methods[method] = MethodMetrics()
        return self.methods[method]
