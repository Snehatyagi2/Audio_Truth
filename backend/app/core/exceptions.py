"""Custom domain exceptions for AudioTruth."""


class AudioTruthError(Exception):
    """Base exception for AudioTruth."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class UnsupportedAudioFormatError(AudioTruthError):
    """Raised when an uploaded file has an unsupported format or MIME type."""

    def __init__(self, message: str = "Unsupported audio format.") -> None:
        super().__init__(message, status_code=415)


class CorruptedAudioError(AudioTruthError):
    """Raised when an audio container cannot be decoded."""

    def __init__(self, message: str = "Audio file is corrupted or unreadable.") -> None:
        super().__init__(message, status_code=422)


class AudioTooLargeError(AudioTruthError):
    """Raised when an uploaded audio file exceeds the size limit."""

    def __init__(self, message: str = "Audio file exceeds maximum allowed size.") -> None:
        super().__init__(message, status_code=413)


class ModelNotLoadedError(AudioTruthError):
    """Raised when inference is requested without a loaded model."""

    def __init__(self, message: str = "No trained speech authenticity model is loaded.") -> None:
        super().__init__(message, status_code=503)
