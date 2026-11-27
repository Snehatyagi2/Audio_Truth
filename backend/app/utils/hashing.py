"""Cryptographic hashing utilities for audio provenance."""

import hashlib
from pathlib import Path


def compute_sha256_bytes(data: bytes) -> str:
    """Compute hex-encoded SHA-256 digest for in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute hex-encoded SHA-256 digest for a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()
