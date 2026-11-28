"""
Configuration settings for SmartSplit MCP server.
Includes path sandboxing, resource limits, and audio DSP parameters.
"""

import os
import sys
from pathlib import Path

# Fix OpenMP runtime initialization conflict on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Base Paths
DEFAULT_OUTPUT_DIR = Path(os.environ.get("SMARTSPLIT_OUTPUT_DIR", Path.home() / ".smartsplit" / "output"))
DEFAULT_CACHE_DIR = Path(os.environ.get("SMARTSPLIT_CACHE_DIR", Path.home() / ".smartsplit" / "cache"))

# Ensure base directories exist
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Security and Resource Limits
MAX_AUDIO_SIZE_BYTES = int(os.environ.get("SMARTSPLIT_MAX_FILE_SIZE", 250 * 1024 * 1024)) # 250 MB
MAX_AUDIO_DURATION_SECONDS = int(os.environ.get("SMARTSPLIT_MAX_DURATION", 1800)) # 30 mins
ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".aiff", ".wma"}

# Restricted system directories that should never be accessed by MCP
DISALLOWED_SYSTEM_ROOTS = [
    "c:\\windows",
    "c:\\program files",
    "c:\\program files (x86)",
    "c:\\recovery",
    "/etc",
    "/sys",
    "/proc",
    "/var",
    "/bin",
    "/sbin",
    "/usr/bin"
]

# Audio Processing Settings
TARGET_SAMPLE_RATE = 44100
STFT_NPERSEG = 2048
STFT_NOVERLAP = 1536
STFT_WINDOW = "hann"

# Frequency Band Definitions (Hz)
FREQ_SUB_BASS_MAX = 60
FREQ_BASS_MIN = 60
FREQ_BASS_MAX = 250
FREQ_LOW_MID_MIN = 250
FREQ_LOW_MID_MAX = 1000
FREQ_HIGH_MID_MIN = 1000
FREQ_HIGH_MID_MAX = 4000
FREQ_TREBLE_MIN = 4000
FREQ_TREBLE_MAX = 8000
FREQ_AIR_MIN = 8000

# Vocal Band definition for center cancellation
VOCAL_BAND_LOW = 110
VOCAL_BAND_HIGH = 8500

# Demucs Settings
DEFAULT_DEMUCS_MODEL = os.environ.get("SMARTSPLIT_DEMUCS_MODEL", "htdemucs")
DEMUCS_DEVICE = os.environ.get("SMARTSPLIT_DEVICE", "cpu")
