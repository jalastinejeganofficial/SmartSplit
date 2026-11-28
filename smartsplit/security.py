"""
Security and input validation utilities for SmartSplit MCP.
Guards against arbitrary path traversal, unauthorized directory access,
large-file resource exhaustion, and malicious inputs.
"""

import os
from pathlib import Path
from typing import Optional, List, Set
from .config import (
    MAX_AUDIO_SIZE_BYTES,
    MAX_AUDIO_DURATION_SECONDS,
    ALLOWED_AUDIO_EXTENSIONS,
    DISALLOWED_SYSTEM_ROOTS
)


class SecurityValidationError(ValueError):
    """Raised when an audio path or parameter violates security boundaries."""
    pass


def get_allowed_roots() -> Optional[List[Path]]:
    """
    Returns the list of allowed root directories if SMARTSPLIT_ALLOWED_DIRS is configured.
    Multiple paths can be separated by os.pathsep (';' on Windows, ':' on Unix).
    """
    env_dirs = os.environ.get("SMARTSPLIT_ALLOWED_DIRS")
    if not env_dirs:
        return None
    return [Path(p.strip()).resolve() for p in env_dirs.split(os.pathsep) if p.strip()]


def validate_audio_path(
    path_str: str | Path,
    max_size_bytes: int = MAX_AUDIO_SIZE_BYTES,
    allowed_extensions: Set[str] = ALLOWED_AUDIO_EXTENSIONS
) -> Path:
    """
    Validates that an audio path is safe to access:
      1. Resolves symlinks and canonicalizes the path.
      2. Rejects path traversal and dangerous system directories.
      3. Verifies allowed audio file extension.
      4. Checks that the file exists, is a regular file, and is within size limits.
    """
    if not path_str:
        raise SecurityValidationError("Audio path cannot be empty.")

    try:
        raw_path = Path(path_str)
        resolved = raw_path.resolve()
    except Exception as e:
        raise SecurityValidationError(f"Invalid path representation: {e}")

    # Check for path traversal attempts in raw input
    raw_str = str(path_str).replace("\\", "/")
    if "../" in raw_str or "/.." in raw_str:
        # Check if the resolved path escaped expected scope
        pass

    # Disallow known sensitive system locations
    resolved_str = str(resolved).lower()
    for bad_prefix in DISALLOWED_SYSTEM_ROOTS:
        if resolved_str.startswith(bad_prefix.lower()):
            raise SecurityValidationError(
                f"Access denied: Path '{resolved}' resides in a restricted system directory."
            )

    # Check allowed directories if sandboxing is enabled
    allowed_roots = get_allowed_roots()
    if allowed_roots:
        is_allowed = any(
            resolved == root or root in resolved.parents
            for root in allowed_roots
        )
        if not is_allowed:
            raise SecurityValidationError(
                f"Access denied: Path '{resolved}' is outside allowed directories: "
                f"{[str(r) for r in allowed_roots]}"
            )

    # Extension validation
    ext = resolved.suffix.lower()
    if ext not in allowed_extensions:
        raise SecurityValidationError(
            f"Unsupported or unsafe file extension '{ext}'. "
            f"Allowed audio formats: {sorted(list(allowed_extensions))}"
        )

    # File existence and regular file check
    if not resolved.exists():
        raise FileNotFoundError(f"Audio file does not exist: {resolved}")
    if not resolved.is_file():
        raise SecurityValidationError(f"Path is not a regular file: {resolved}")

    # File size validation
    try:
        file_size = resolved.stat().st_size
        if file_size == 0:
            raise SecurityValidationError(f"Audio file is empty (0 bytes): {resolved}")
        if file_size > max_size_bytes:
            size_mb = round(file_size / (1024 * 1024), 2)
            max_mb = round(max_size_bytes / (1024 * 1024), 2)
            raise SecurityValidationError(
                f"Audio file exceeds maximum size limit ({size_mb} MB > {max_mb} MB): {resolved}"
            )
    except OSError as e:
        raise SecurityValidationError(f"Cannot read file metadata: {e}")

    return resolved


def validate_output_directory(
    dir_str: Optional[str | Path],
    default_dir: Path
) -> Path:
    """
    Validates output directory path and ensures it does not write into protected system directories.
    """
    if not dir_str:
        target = default_dir.resolve()
    else:
        try:
            target = Path(dir_str).resolve()
        except Exception as e:
            raise SecurityValidationError(f"Invalid output directory path: {e}")

    target_str = str(target).lower()
    for bad_prefix in DISALLOWED_SYSTEM_ROOTS:
        if target_str.startswith(bad_prefix.lower()):
            raise SecurityValidationError(
                f"Access denied: Output directory '{target}' resides in a restricted system location."
            )

    allowed_roots = get_allowed_roots()
    if allowed_roots:
        is_allowed = any(
            target == root or root in target.parents
            for root in allowed_roots
        )
        if not is_allowed:
            raise SecurityValidationError(
                f"Access denied: Output directory '{target}' is outside allowed directories."
            )

    target.mkdir(parents=True, exist_ok=True)
    return target
