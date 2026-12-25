class DataContractError(ValueError):
    """Raised when input data violates a declared schema or provenance contract."""


class FutureInformationError(DataContractError):
    """Raised when a value was unavailable at the forecast issuance timestamp."""


class LicensedDataRequiredError(DataContractError):
    """Raised when empirical work is attempted without licensed intraday data."""

