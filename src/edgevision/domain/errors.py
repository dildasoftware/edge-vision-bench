"""Error taxonomy (plan §2.1, error classes table)."""

from __future__ import annotations


class EdgeVisionError(Exception):
    """Base class for all project-specific errors."""


class ConfigError(EdgeVisionError):
    """Configuration is invalid; the process refuses to start."""


class ModelIntegrityError(EdgeVisionError):
    """A model file does not match its manifest (SHA-256 mismatch or missing file)."""


class BackendUnavailableError(EdgeVisionError):
    """The requested execution provider is not available and strict mode is on."""


class SourceOpenError(EdgeVisionError):
    """A frame source could not be opened, or was used before `open()`."""


class SourceLostError(EdgeVisionError):
    """A live frame source disconnected or stopped delivering frames."""


class EndOfStream(EdgeVisionError):  # noqa: N818 - a control-flow signal, not a failure
    """A finite frame source (e.g. a video file) has no more frames."""
