"""Safe file handling and immutable raw audio persistence."""

import re
from pathlib import Path

from backend.app.core.exceptions import UnsupportedAudioFormatError


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str | None) -> str:
    """Sanitize a user-supplied filename to prevent path traversal."""
    if not filename:
        return "upload.wav"
    base = Path(filename).name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or "upload.wav"


def validate_audio_extension(
    filename: str | None,
    supported_extensions: tuple[str, ...],
) -> str:
    """Validate that the filename has an allowed audio extension."""
    sanitized = sanitize_filename(filename)
    ext = Path(sanitized).suffix.lower()
    if ext not in supported_extensions:
        raise UnsupportedAudioFormatError(
            f"Unsupported audio extension '{ext or 'none'}'. "
            f"Supported formats: {', '.join(supported_extensions)}."
        )
    return ext


def save_raw_immutable(
    data: bytes,
    sha256_hex: str,
    raw_dir: Path,
    extension: str,
) -> Path:
    """
    Persist raw audio bytes immutably by content hash.

    If a file with the same SHA-256 already exists, it is never overwritten.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"{sha256_hex}{extension}"
    if not target.exists():
        target.write_bytes(data)
    return target
