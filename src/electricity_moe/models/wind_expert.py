"""WindExpert feature specification."""

from electricity_moe.models.base import BaseExpert


class WindExpert(BaseExpert):
    name = "wind"
