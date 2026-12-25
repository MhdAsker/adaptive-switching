"""Grid-side dispatch and stored-energy accounting."""

from math import isclose, isfinite
from typing import Literal

from pydantic import BaseModel, Field, model_validator

TOL = 1e-7


class Battery(BaseModel, frozen=True, extra="forbid", allow_inf_nan=False):
    capacity_mwh: float = Field(default=2, gt=0)
    charge_mw: float = Field(default=1, gt=0)
    discharge_mw: float = Field(default=1, gt=0)
    eta_charge: float = Field(default=0.9486832980505138, gt=0, le=1)
    eta_discharge: float = Field(default=0.9486832980505138, gt=0, le=1)
    round_trip_efficiency: float = Field(default=0.9, gt=0, le=1)
    min_soc: float = Field(default=0.1, ge=0, lt=1)
    max_soc: float = Field(default=0.9, gt=0, le=1)
    initial_soc: float = Field(default=0.5, ge=0, le=1)
    self_discharge_per_hour: float = Field(default=0, ge=0, lt=1)
    auxiliary_mw: float = Field(default=0, ge=0)
    degradation_eur_mwh: float = Field(default=5, ge=0)
    max_daily_cycles: float | None = Field(default=None, gt=0)
    terminal: Literal["fixed", "minimum", "value"] = "value"
    terminal_soc: float = Field(default=0.5, ge=0, le=1)
    inventory_eur_mwh: float = Field(default=50, ge=0)

    @model_validator(mode="after")
    def consistent(self):
        if not self.min_soc < self.max_soc:
            raise ValueError("state-of-charge bounds must enclose a positive range")
        for value in (self.initial_soc, self.terminal_soc):
            if not self.min_soc <= value <= self.max_soc:
                raise ValueError("initial and terminal SOC must lie within battery bounds")
        if not isclose(self.eta_charge * self.eta_discharge, self.round_trip_efficiency):
            raise ValueError("charge and discharge efficiencies must match round-trip efficiency")
        return self

    @property
    def lower(self) -> float:
        return self.capacity_mwh * self.min_soc

    @property
    def upper(self) -> float:
        return self.capacity_mwh * self.max_soc

    @property
    def initial(self) -> float:
        return self.capacity_mwh * self.initial_soc

    def retention(self, hours: float) -> float:
        return (1 - self.self_discharge_per_hour) ** hours

    def step(self, energy: float, charge: float, discharge: float, hours: float) -> float:
        if not all(isfinite(x) for x in (energy, charge, discharge, hours)) or hours <= 0:
            raise ValueError("invalid dispatch input")
        if not (
            self.lower - TOL <= energy <= self.upper + TOL
            and -TOL <= charge <= self.charge_mw + TOL
            and -TOL <= discharge <= self.discharge_mw + TOL
            and min(charge, discharge) <= TOL
        ):
            raise ValueError("invalid initial energy, power, or operating mode")
        result = (
            self.retention(hours) * energy
            + self.eta_charge * charge * hours
            - discharge * hours / self.eta_discharge
            - self.auxiliary_mw * hours
        )
        if not self.lower - TOL <= result <= self.upper + TOL:
            raise ValueError("end energy violates battery bounds")
        return result
