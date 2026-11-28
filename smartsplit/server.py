"""
SmartSplit MCP Server 2.0
Model Context Protocol (MCP) server providing cutting-edge audio intelligence,
acoustic reverse-engineering, spectral sound surgery, practice loops,
AI self-repair, and natural-language music remixing for AI agents and LLMs.
"""

import sys
import json
from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np

from mcp.server.mcpserver import MCPServer

from .analyzer import MusicAnalyzer
from .separator import StemSeparator
from .sound_surgery import SoundSurgeon
from .reverse_engineer import MusicReverseEngineer
from .practice_studio import PracticeStudio
from .repair_eval import RepairEvaluator
from .remix_engine import RemixEngine
from .live_stream import LiveStreamAnalyzer
from .audio_utils import load_audio, format_duration
from .security import validate_audio_path, validate_output_directory, SecurityValidationError
from .config import DEFAULT_OUTPUT_DIR

# Initialize MCP Server
app = MCPServer(
    name="smartsplit",
    version="2.0.0",
    description="SmartSplit Studio MCP: Sound Surgery, AI Music Reverse Engineering, Practice Studio, Self-Repair, and NLP Audio Remixer"
)

# Shared service singletons
_analyzer = MusicAnalyzer()
_separator = StemSeparator()
_surgeon = SoundSurgeon()
_reverse_engineer = MusicReverseEngineer()
_practice_studio = PracticeStudio()
_repair_eval = RepairEvaluator()
_remix_engine = RemixEngine()
_live_stream = LiveStreamAnalyzer()


def _format_error(e: Exception) -> str:
    err_type = "security_or_file_error" if isinstance(e, (SecurityValidationError, FileNotFoundError)) else "internal_error"
    return json.dumps({
        "status": "error",
        "error_type": err_type,
        "message": str(e)
    }, indent=2)


# =====================================================================
# 1. Core Acoustic Inspection & Instrument Detection
# =====================================================================

@app.tool(
    name="analyze_music",
    description=(
        "Performs in-depth acoustic inspection on an audio file (MP3, WAV, FLAC, M4A). "
        "Calculates acoustic presence scores for instruments (Vocals, Drums, Bass, Guitars/Keys, Cymbals), "
        "estimates tempo (BPM), dynamic range, stereo width, frequency distribution, "
        "and evaluates vocal separation difficulty tier with acoustic rationale."
    )
)
def analyze_music(audio_path: str, sample_limit_seconds: float = 60.0) -> str:
    try:
        validated_path = validate_audio_path(audio_path)
        analyzer = MusicAnalyzer(sample_limit_seconds=sample_limit_seconds)
        result = analyzer.analyze(validated_path)
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


@app.tool(
    name="detect_instruments",
    description=(
        "Identifies what instruments are prominent in the mix using spectral heuristics. "
        "Returns heuristic presence scores (0-100%), frequency ranges, stereo staging, and acoustic notes."
    )
)
def detect_instruments(audio_path: str) -> str:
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
    except Exception as e:
        return _format_error(e)


# =====================================================================
# 2. Separation Tools (Vocals, Stems, Instruments)
# =====================================================================

@app.tool(
    name="remove_vocals",
    description=(
        "Removes lead vocals from a song to create an instrumental backing track and vocal stem. "
        "Supports 'fast' (Stereo-aware DSP with transient protection, <2s) or 'demucs' (Deep Neural Network)."
    )
)
def remove_vocals(
    audio_path: str,
    quality: str = "fast",
    high_attenuation: bool = True,
    zero_bleed: Optional[bool] = None,
    output_dir: Optional[str] = None
) -> str:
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
    except Exception as e:
        return _format_error(e)


@app.tool(
    name="isolate_instrument",
    description=(
        "Isolates a single musical element: 'vocals', 'instrumental', 'bass', 'drums', or 'other'. "
        "DSP mode operates in <1s; 'high' quality runs learned Demucs source separation."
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
    except Exception as e:
        return _format_error(e)


@app.tool(
    name="separate_stems",
    description=(
        "Splits audio into 2 stems (vocals/instrumental) or 4 stems (vocals/drums/bass/other). "
        "Quality 'fast' applies spectral & transient DSP; quality 'demucs' runs Facebook Demucs neural model."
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
    except Exception as e:
        return _format_error(e)


@app.tool(
    name="get_audio_info",
    description="Retrieves audio file properties: duration, sample rate, peak dBFS, RMS dBFS, and dynamic range."
)
def get_audio_info(audio_path: str) -> str:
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
    except Exception as e:
        return _format_error(e)


# =====================================================================
# 3. Innovation 1 & 4 — Sound Surgery & Spectral Fingerprint Search
# =====================================================================

@app.tool(
    name="sound_surgery",
    description=(
        "Innovation 1 — Sound Surgery: Surgically carves out (suppresses) or isolates a specific sound "
        "from defined time [time_start, time_end] and frequency [freq_low, freq_high] bounds in the spectrogram. "
        "Applies 2D Hann edge smoothing to prevent audio clicks or phase artifacts."
    )
)
def sound_surgery(
    audio_path: str,
    time_start: float,
    time_end: float,
    freq_low: float = 20.0,
    freq_high: float = 20000.0,
    mode: str = "suppress",
    attenuation_strength: float = 0.90,
    output_dir: Optional[str] = None
) -> str:
    """
    Surgically edit spectrogram region.
    
    Args:
        audio_path: Path to audio file.
        time_start: Start timestamp in seconds.
        time_end: End timestamp in seconds.
        freq_low: Lower frequency cutoff in Hz (default: 20 Hz).
        freq_high: Upper frequency cutoff in Hz (default: 20000 Hz).
        mode: 'suppress' (remove sound) or 'isolate' (keep only this sound).
        attenuation_strength: Removal depth between 0.0 and 1.0 (default: 0.90).
        output_dir: Destination directory.
    """
    try:
        result = _surgeon.apply_sound_surgery(
            audio_path=audio_path,
            time_start=time_start,
            time_end=time_end,
            freq_low=freq_low,
            freq_high=freq_high,
            mode=mode,
            attenuation_strength=attenuation_strength,
            output_dir=output_dir
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


@app.tool(
    name="find_sound_fingerprint",
    description=(
        "Innovation 4 — Sound Fingerprint Search: Extracts an acoustic spectral fingerprint from a reference "
        "time window and scans the entire track to find all occurrences of that sound, repeated riff, or vocal motif."
    )
)
def find_sound_fingerprint(
    audio_path: str,
    ref_time_start: float,
    ref_time_end: float,
    freq_low: float = 60.0,
    freq_high: float = 14000.0,
    similarity_threshold: float = 0.65
) -> str:
    try:
        result = _surgeon.find_sound_fingerprint(
            audio_path=audio_path,
            ref_time_start=ref_time_start,
            ref_time_end=ref_time_end,
            freq_low=freq_low,
            freq_high=freq_high,
            similarity_threshold=similarity_threshold
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


@app.tool(
    name="remove_recurring_sound",
    description=(
        "Combines Sound Fingerprint Search + Sound Surgery: Locates all recurring instances of a selected sound "
        "and surgically suppresses them across the entire track."
    )
)
def remove_recurring_sound(
    audio_path: str,
    ref_time_start: float,
    ref_time_end: float,
    freq_low: float = 60.0,
    freq_high: float = 14000.0,
    similarity_threshold: float = 0.65,
    attenuation_strength: float = 0.85,
    output_dir: Optional[str] = None
) -> str:
    try:
        result = _surgeon.remove_recurring_sound(
            audio_path=audio_path,
            ref_time_start=ref_time_start,
            ref_time_end=ref_time_end,
            freq_low=freq_low,
            freq_high=freq_high,
            similarity_threshold=similarity_threshold,
            attenuation_strength=attenuation_strength,
            output_dir=output_dir
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


# =====================================================================
# 4. Innovation 2 & 9 — Reverse Engineering & Confidence Map
# =====================================================================

@app.tool(
    name="reverse_engineer_song",
    description=(
        "Innovation 2 — AI Music Reverse Engineer: Analyzes arrangement timeline, tracks instrument entrances "
        "(piano enters, drums drop, vocal begins), energy dynamics, and classifies song sections (Intro, Verse, Chorus, Outro)."
    )
)
def reverse_engineer_song(audio_path: str, window_sec: float = 2.0) -> str:
    try:
        result = _reverse_engineer.reverse_engineer_song(audio_path, window_sec=window_sec)
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


@app.tool(
    name="explain_mix_contrast",
    description=(
        "Innovation 2 — Music Learning: Answers 'Why does this chorus sound bigger than the verse?' "
        "Directly compares two sections and explains differences in loudness (dB), stereo arrangement width, "
        "frequency air/sub distribution, and transient energy density."
    )
)
def explain_mix_contrast(
    audio_path: str,
    time_a_sec: Optional[float] = None,
    time_b_sec: Optional[float] = None,
    section_a_name: str = "Verse",
    section_b_name: str = "Chorus"
) -> str:
    try:
        result = _reverse_engineer.explain_mix_contrast(
            audio_path,
            time_a_sec=time_a_sec,
            time_b_sec=time_b_sec,
            section_a_name=section_a_name,
            section_b_name=section_b_name
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


@app.tool(
    name="get_separation_confidence_map",
    description=(
        "Innovation 9 — Separation Confidence Map: Generates a time-varying separation confidence map across "
        "the track, detailing why separation quality varies by section (high confidence in dry verse vs challenges in dense chorus)."
    )
)
def get_separation_confidence_map(audio_path: str, segment_duration_sec: float = 4.0) -> str:
    try:
        result = _reverse_engineer.generate_confidence_map(audio_path, segment_duration_sec=segment_duration_sec)
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


# =====================================================================
# 5. Innovation 3 — Instrument Time Machine (Practice Studio)
# =====================================================================

@app.tool(
    name="practice_instrument_loop",
    description=(
        "Innovation 3 — Instrument Time Machine: Generates an instrument-focused learning bundle for Bass, Drums, "
        "Vocals, or Guitars. Creates isolated solo stem, minus-one play-along backing track, and pitch-preserved "
        "slow-down practice versions (0.5x, 0.75x, 0.85x, 1.0x) with estimated notes and difficulty advice."
    )
)
def practice_instrument_loop(
    audio_path: str,
    target_instrument: str = "bass",
    section: str = "chorus",
    time_start_sec: Optional[float] = None,
    time_end_sec: Optional[float] = None,
    speed_ratio: float = 0.80,
    output_dir: Optional[str] = None
) -> str:
    try:
        result = _practice_studio.create_practice_session(
            audio_path=audio_path,
            target_instrument=target_instrument,
            section=section,
            time_start_sec=time_start_sec,
            time_end_sec=time_end_sec,
            speed_ratio=speed_ratio,
            output_dir=output_dir
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


# =====================================================================
# 6. Innovation 5 & 10 — Self-Repair & Model Playground
# =====================================================================

@app.tool(
    name="repair_and_evaluate_stems",
    description=(
        "Innovation 5 — AI Separation Repair & Self-Evaluation: Evaluates separated stems for residual bleed and "
        "hollow void distortion. Automatically applies adaptive Wiener polishing to deliver clean, artifact-free stems."
    )
)
def repair_and_evaluate_stems(
    audio_path: str,
    quality: str = "fast",
    auto_repair: bool = True,
    output_dir: Optional[str] = None
) -> str:
    try:
        result = _repair_eval.evaluate_and_repair(
            audio_path=audio_path,
            quality=quality,
            auto_repair=auto_repair,
            output_dir=output_dir
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


@app.tool(
    name="compare_separation_models",
    description=(
        "Innovation 10 — Model Playground: Benchmarks separation models (Fast DSP vs Transient DSP vs Demucs) "
        "side-by-side on a preview slice, returning synchronized stems and a comparative scorecard."
    )
)
def compare_separation_models(
    audio_path: str,
    sample_duration_sec: float = 12.0,
    output_dir: Optional[str] = None
) -> str:
    try:
        result = _repair_eval.compare_models_playground(
            audio_path=audio_path,
            sample_duration_sec=sample_duration_sec,
            output_dir=output_dir
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


# =====================================================================
# 7. Innovation 6 & 8 — What If Remix & NLP Workflow Agent
# =====================================================================

@app.tool(
    name="remix_what_if",
    description=(
        "Innovation 6 — The 'What If?' Music Remixer: Creatively re-balances a song using DSP stem chains: "
        "adjust drums gain (dB), softer bass, vocals gain, stereo widening, vocal de-reverberation, and tempo."
    )
)
def remix_what_if(
    audio_path: str,
    drums_gain_db: float = 0.0,
    bass_gain_db: float = 0.0,
    vocals_gain_db: float = 0.0,
    other_gain_db: float = 0.0,
    instrumental_stereo_width: float = 1.0,
    vocal_de_reverb: bool = False,
    tempo_speed_ratio: float = 1.0,
    quality: str = "fast",
    output_dir: Optional[str] = None
) -> str:
    try:
        result = _remix_engine.remix_what_if(
            audio_path=audio_path,
            drums_gain_db=drums_gain_db,
            bass_gain_db=bass_gain_db,
            vocals_gain_db=vocals_gain_db,
            other_gain_db=other_gain_db,
            instrumental_stereo_width=instrumental_stereo_width,
            vocal_de_reverb=vocal_de_reverb,
            tempo_speed_ratio=tempo_speed_ratio,
            quality=quality,
            output_dir=output_dir
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


@app.tool(
    name="natural_language_workflow",
    description=(
        "Innovation 8 & Flagship Intelligence Studio: Autonomous audio agent executing end-to-end user goals. "
        "Example prompt: 'I want to practice singing: remove lead vocals, lower drums by 3dB, slow to 80%, and loop the chorus.'"
    )
)
def natural_language_workflow(
    audio_path: str,
    instruction_prompt: str,
    output_dir: Optional[str] = None
) -> str:
    try:
        result = _remix_engine.execute_natural_language_workflow(
            audio_path=audio_path,
            instruction_prompt=instruction_prompt,
            output_dir=output_dir
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


# =====================================================================
# 8. Innovation 7 — SmartSplit Live
# =====================================================================

@app.tool(
    name="analyze_live_stream",
    description=(
        "Innovation 7 — SmartSplit Live: Simulates real-time chunk streaming intelligence, "
        "tracking vocal entrances, drops, transition buildups, and instantaneous telemetry."
    )
)
def analyze_live_stream(
    audio_path: str,
    chunk_duration_sec: float = 1.0,
    max_chunks: int = 10
) -> str:
    try:
        result = _live_stream.process_file_in_chunks(
            audio_path=audio_path,
            chunk_duration_sec=chunk_duration_sec,
            max_chunks=max_chunks
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _format_error(e)


def main():
    """CLI entrypoint for SmartSplit MCP server."""
    app.run(transport="stdio")


if __name__ == "__main__":
    main()
