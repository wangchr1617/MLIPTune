"""Exceptions raised at the workflow's public boundaries."""


class MLIPTuneError(ValueError):
    """Base class for user-correctable MLIPTune errors."""


class ConfigError(MLIPTuneError):
    """A project setting or input cannot be used as supplied."""


class StageOrderError(MLIPTuneError):
    """A required stage or execution handoff is still pending."""


class IntegrityError(MLIPTuneError):
    """An artifact could not be verified against its recorded identity."""


class GateNotPassedError(MLIPTuneError):
    """A fitted checkpoint is ineligible for the requested downstream use."""
