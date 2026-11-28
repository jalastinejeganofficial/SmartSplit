"""
SmartSplit MCP Server
Model Context Protocol (MCP) server providing acoustic music analysis, instrument detection,
and vocal & stem separation tools for AI agents and LLMs.
"""

import sys
import json
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np

from mcp.server.mcpserver import MCPServer

from .analyzer import MusicAnalyzer
from .separator import StemSeparator
from .audio_utils import load_audio, format_duration
from .security import validate_audio_path, validate_output_directory, SecurityValidationError
from .config import DEFAULT_OUTPUT_DIR

# Initialize MCP Server
app = MCPServer(
    name="smartsplit",
    version="1.1.0",
    description="SmartSplit MCP Server: Acoustic Music Analysis, Heuristic Instrument Detection, and Vocal & Stem Separation"
)

# Shared instances
_analyzer = MusicAnalyzer()
_separator = StemSeparator()


@app.tool(
    name="analyze_music",
    description=(
        "Performs acoustic inspection on an audio file (MP3, WAV, FLAC, M4A). "
        "Calculates acoustic presence heuristic scores for musical instruments (Vocals, Drums, Bass, Guitars/Keys, Cymbals), "
        "estimates tempo (BPM), dynamic range, stereo width (mid/side balance), frequency band distribution, "
        "and evaluates vocal separation difficulty tier (Easy, Moderate, Challenging) with acoustic rationale."
    )
)
def analyze_music(
    audio_path: str,
    sample_limit_seconds: float = 60.0
) -> str:
    """
    Analyze music audio file.
    
    Args:
        audio_path: Path to the audio file.
        sample_limit_seconds: Duration of audio in seconds to analyze for acoustic inspection (default: 60.0).
    """
    try:
        validated_path = validate_audio_path(audio_path)
        analyzer = MusicAnalyzer(sample_limit_seconds=sample_limit_seconds)
        result = analyzer.analyze(validated_path)
        return json.dumps(result, indent=2)
    except (SecurityValidationError, FileNotFoundError) as e:
        return json.dumps({
            "status": "error",
            "error_type": "security_or_file_error",
            "message": str(e)
        }, indent=2)
    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_type": "internal_error",
            "message": f"Failed to analyze music: {str(e)}"
        }, indent=2)


@app.tool(
    name="detect_instruments",
    description=(
        "Analyzes an audio file and identifies what instruments are acoustically prominent in the mix. "
        "Returns heuristic presence scores (0-100%), frequency ranges, stereo staging, and acoustic notes "
        "for Vocals, Drums & Percussion, Bass, Guitars/Keyboards/Synths, and Cymbals."
    )
)
def detect_instruments(audio_path: str) -> str:
    """
    Detect musical instruments in an audio track using spectral heuristics.
    
    Args:
        audio_path: Path to the audio file.
    """
    try:
        validated_path = validate_audio_path(audio_path)
        result = _analyzer.analyze(validated_path)
        payload = {
            "status": "success",
            "file_name": result["file_name"],
            "duration": result["audio_specs"]["duration_formatted"],
            "analysis_type": "acoustic_spectral_heuristic",
            "detected_instruments": result["detected_instruments"],
            "summary": (
                f"Instrument Analysis for '{result['file_name']}': " +
                ", ".join([f"{i['name']} ({i['heuristic_score']}%)" for i in result['detected_instruments'] if i['detected']])
            )
        }
        return json.dumps(payload, indent=2)
    except (SecurityValidationError, FileNotFoundError) as e:
        return json.dumps({
            "status": "error",
            "error_type": "security_or_file_error",
            "message": str(e)
        }, indent=2)
    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_type": "internal_error",
            "message": f"Failed to detect instruments: {str(e)}"
        }, indent=2)


@app.tool(
    name="remove_vocals",
    description=(
        "Removes lead vocals from a song to create an instrumental backing track and an isolated vocal stem. "
        "Supports two separation engines: 'fast' (Instant ~1-2s stereo-aware DSP center cancellation with transient protection) "
        "or 'demucs'/'high' (Facebook Demucs neural source separation for complex polyphonic mixes)."
    )
)
def remove_vocals(
    audio_path: str,
    quality: str = "fast",
    high_attenuation: bool = True,
    zero_bleed: Optional[bool] = None,
    output_dir: Optional[str] = None
) -> str:
    """
    Remove vocals from audio file.
    
    Args:
        audio_path: Path to the source song or audio file.
        quality: 'fast' (Instant stereo DSP, ~1-2s) or 'demucs' / 'high' (Demucs Deep Neural Network).
        high_attenuation: Whether to apply active side-channel de-reverberation and high-attenuation masking (default: True).
        zero_bleed: Backward compatibility alias for high_attenuation.
        output_dir: Optional directory to store separated stems. If omitted, uses ~/.smartsplit/output.
    """
    try:
        validated_path = validate_audio_path(audio_path)
        result = _separator.separate_vocals(
            validated_path,
            quality=quality,
            high_attenuation=high_attenuation,
            zero_bleed=zero_bleed,
            output_dir=output_dir
        )
        return json.dumps(result, indent=2)
    except (SecurityValidationError, FileNotFoundError) as e:
        return json.dumps({
            "status": "error",
            "error_type": "security_or_file_error",
            "message": str(e)
        }, indent=2)
    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_type": "internal_error",
            "message": f"Vocal removal failed: {str(e)}"
        }, indent=2)


@app.tool(
    name="isolate_instrument",
    description=(
        "Isolates a single specific musical element or instrument from an audio mix. "
        "Supported targets: 'vocals', 'instrumental', 'bass', 'drums', or 'other'. "
        "Uses stereo DSP filtering in 'fast' mode, or learned Demucs neural separation in 'high' mode."
    )
)
def isolate_instrument(
    audio_path: str,
    instrument: str = "vocals",
    quality: str = "fast",
    high_attenuation: bool = True,
    zero_bleed: Optional[bool] = None,
    output_dir: Optional[str] = None
) -> str:
    """
    Isolate a specific instrument or stem from audio.
    
    Args:
        audio_path: Path to the audio file.
        instrument: Target to isolate: 'vocals', 'instrumental', 'drums', 'bass', or 'other'.
        quality: 'fast' (Instant DSP) or 'high'/'demucs' (Demucs Neural Network).
        high_attenuation: Enable high-attenuation stopband masks (default: True).
        zero_bleed: Backward compatibility alias for high_attenuation.
        output_dir: Optional destination directory for output stem.
    """
    try:
        validated_path = validate_audio_path(audio_path)
        result = _separator.isolate_instrument(
            validated_path,
            target_instrument=instrument,
            quality=quality,
            high_attenuation=high_attenuation,
            zero_bleed=zero_bleed,
            output_dir=output_dir
        )
        return json.dumps(result, indent=2)
    except (SecurityValidationError, FileNotFoundError) as e:
        return json.dumps({
            "status": "error",
            "error_type": "security_or_file_error",
            "message": str(e)
        }, indent=2)
    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_type": "internal_error",
            "message": f"Instrument isolation failed: {str(e)}"
        }, indent=2)


@app.tool(
    name="separate_stems",
    description=(
        "Splits an audio track into isolated stems. "
        "Supports 2-stem separation (vocals + instrumental) or 4-stem separation (vocals + drums + bass + other). "
        "Quality 'fast' applies spectral & transient DSP filtering; quality 'demucs'/'high' runs Facebook Demucs neural model."
    )
)
def separate_stems(
    audio_path: str,
    stems: int = 2,
    quality: str = "fast",
    high_attenuation: bool = True,
    zero_bleed: Optional[bool] = None,
    output_dir: Optional[str] = None
) -> str:
    """
    Separate track into 2 or 4 stems.
    
    Args:
        audio_path: Path to the audio file.
        stems: 2 (vocals, instrumental) or 4 (vocals, drums, bass, other). Default is 2.
        quality: 'fast' (instant mathematical DSP) or 'demucs' / 'high' (Demucs Neural Network).
        high_attenuation: Enable high-attenuation stopbands and stereo de-reverberation (default: True).
        zero_bleed: Backward compatibility alias for high_attenuation.
        output_dir: Directory where separated WAV stems will be written.
    """
    try:
        validated_path = validate_audio_path(audio_path)
        result = _separator.separate_stems(
            validated_path,
            stems=stems,
            quality=quality,
            high_attenuation=high_attenuation,
            zero_bleed=zero_bleed,
            output_dir=output_dir
        )
        return json.dumps(result, indent=2)
    except (SecurityValidationError, FileNotFoundError) as e:
        return json.dumps({
            "status": "error",
            "error_type": "security_or_file_error",
            "message": str(e)
        }, indent=2)
    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_type": "internal_error",
            "message": f"Stem separation failed: {str(e)}"
        }, indent=2)


@app.tool(
    name="get_audio_info",
    description=(
        "Retrieves technical metadata and audio properties of an audio file without stem separation: "
        "duration, sample rate, channel count, peak level (dBFS), RMS level (dBFS), and dynamic range."
    )
)
def get_audio_info(audio_path: str) -> str:
    """
    Get quick technical audio file metadata.
    
    Args:
        audio_path: Path to the audio file.
    """
    try:
        path = validate_audio_path(audio_path)
        data, sr = load_audio(path)
        duration_sec = len(data) / float(sr)
        eps = 1e-12
        rms = float(np.sqrt(np.mean(data ** 2) + eps))
        peak = float(np.max(np.abs(data)))
        
        info = {
            "status": "success",
            "file_name": path.name,
            "file_path": str(path),
            "file_size_bytes": path.stat().st_size,
            "duration_seconds": round(duration_sec, 2),
            "duration_formatted": format_duration(duration_sec),
            "sample_rate": sr,
            "channels": data.shape[1] if data.ndim > 1 else 1,
            "peak_dbfs": round(float(20.0 * np.log10(peak + eps)), 1),
            "rms_dbfs": round(float(20.0 * np.log10(rms + eps)), 1),
            "dynamic_range_db": round(abs(float(20.0 * np.log10(peak + eps)) - float(20.0 * np.log10(rms + eps))), 1)
        }
        return json.dumps(info, indent=2)
    except (SecurityValidationError, FileNotFoundError) as e:
        return json.dumps({
            "status": "error",
            "error_type": "security_or_file_error",
            "message": str(e)
        }, indent=2)
    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_type": "internal_error",
            "message": f"Failed to inspect audio: {str(e)}"
        }, indent=2)


def main():
    """CLI entrypoint for SmartSplit MCP server."""
    app.run(transport="stdio")


if __name__ == "__main__":
    main()
