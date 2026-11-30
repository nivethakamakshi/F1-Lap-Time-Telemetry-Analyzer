"""Exception types shared by every data source.

They live in their own module so that the individual data-source loaders can
raise them without importing ``src.data_loader`` (which would be circular).
"""

from __future__ import annotations


class SessionLoadError(RuntimeError):
    """Raised when a session cannot be located, loaded or is empty."""


class InvalidDriverError(ValueError):
    """Raised when a requested driver is not part of the loaded session."""
