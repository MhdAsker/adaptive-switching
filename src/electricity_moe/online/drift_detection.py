"""Causal two-sided CUSUM indicators for degradation and covariate change."""

from datetime import datetime

from pydantic import AwareDatetime, BaseModel, Field


class CUSUM(BaseModel):
    n: int = 0
    mean: float = 0.0
    positive: float = 0.0
    negative: float = 0.0
    last_alert: AwareDatetime | None = None

    def update(
        self,
        value: float,
        at: datetime,
        *,
        threshold: float,
        slack: float,
        warmup: int,
    ) -> bool:
        self.n += 1
        if self.n <= warmup:
            self.mean += (value - self.mean) / self.n
            return False
        deviation = value - self.mean
        self.positive = max(0.0, self.positive + deviation - slack)
        self.negative = max(0.0, self.negative - deviation - slack)
        if max(self.positive, self.negative) > threshold:
            self.last_alert = at
            self.n = 1
            self.mean = value
            self.positive = self.negative = 0.0
            return True
        return False


class DriftState(BaseModel):
    performance: CUSUM = Field(default_factory=CUSUM)
    residual: CUSUM = Field(default_factory=CUSUM)
    covariates: dict[str, CUSUM] = Field(default_factory=dict)
    expert_degradation: dict[str, CUSUM] = Field(default_factory=dict)
