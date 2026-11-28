"""
SmartSplit Live: Real-Time Streaming Audio Intelligence.
Innovation 7:
  - Streaming audio chunk processor maintaining low-latency state context.
  - Detects vocal entrances, dynamic drops, transitions, and instantaneous tempo pulses on live chunks.
"""

from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np

from .audio_utils import load_audio, format_duration
from .security import validate_audio_path


class LiveStreamAnalyzer:
    """Stateful streaming audio chunk analyzer."""

    def __init__(self):
        self.state_history: List[Dict[str, Any]] = []
        self.total_processed_seconds: float = 0.0

    def analyze_chunk(
        self,
        chunk_data: np.ndarray,
        sr: int = 44100,
        chunk_index: int = 0
    ) -> Dict[str, Any]:
        """
        Processes a real-time chunk of audio (e.g. 0.5s - 2.0s buffer).
        Tracks instantaneous RMS, transient flux, vocal presence trigger, and drop alerts.
        """
        eps = 1e-12
        chunk_len = len(chunk_data)
        chunk_dur = chunk_len / float(sr)
        self.total_processed_seconds += chunk_dur

        is_stereo = (chunk_data.ndim == 2)
        left = chunk_data[:, 0] if is_stereo else chunk_data
        right = chunk_data[:, 1] if is_stereo else chunk_data
        mid = (left + right) * 0.5
        side = (left - right) * 0.5

        # 1. Instantaneous Loudness
        rms = float(np.sqrt(np.mean(chunk_data ** 2) + eps))
        rms_db = round(float(20.0 * np.log10(rms + eps)), 1)
        peak = float(np.max(np.abs(chunk_data)))
        peak_db = round(float(20.0 * np.log10(peak + eps)), 1)

        # 2. Stereo Width
        rms_m = float(np.sqrt(np.mean(mid ** 2) + eps))
        rms_s = float(np.sqrt(np.mean(side ** 2) + eps))
        width = round(float(rms_s / (rms_m + rms_s + eps)), 3)

        # 3. Frequency Spectrum
        fft = np.abs(np.fft.rfft(mid))
        freqs = np.fft.rfftfreq(len(mid), 1.0 / sr)
        tot_power = np.sum(fft ** 2) + eps

        sub_energy = float(np.sum(fft[freqs < 120] ** 2) / tot_power)
        vocal_energy = float(np.sum(fft[(freqs >= 250) & (freqs <= 3500)] ** 2) / tot_power)
        high_energy = float(np.sum(fft[freqs > 6000] ** 2) / tot_power)

        # 4. Transient Attack Strength
        diff = np.diff(mid)
        transient_score = float(np.std(diff) / (np.mean(np.abs(mid)) + eps))

        # 5. Live State Intelligence Triggers
        triggers = []
        is_vocal_active = (vocal_energy > 0.30 and width < 0.40 and rms_db > -35.0)
        if is_vocal_active:
            triggers.append("Vocal Voice Active (Center Mid Threshold Triggered)")

        # Drop detection: sudden high sub-bass + high transient attack
        is_drop = (sub_energy > 0.22 and transient_score > 2.0 and rms_db > -24.0)
        if is_drop:
            triggers.append("Drop / Heavy Beat Impact Detected")

        # Energy buildup detection
        if len(self.state_history) >= 2:
            prev_rms = self.state_history[-1]["rms_dbfs"]
            prev_prev_rms = self.state_history[-2]["rms_dbfs"]
            if rms_db > prev_rms + 2.0 and prev_rms > prev_prev_rms + 1.5:
                triggers.append("Dynamic Buildup / Energy Crescendo")

        chunk_telemetry = {
            "chunk_index": chunk_index,
            "timestamp_sec": round(self.total_processed_seconds, 2),
            "timestamp_formatted": format_duration(self.total_processed_seconds),
            "rms_dbfs": rms_db,
            "peak_dbfs": peak_db,
            "stereo_width": width,
            "spectral_bands": {
                "sub_bass_energy_pct": round(sub_energy * 100.0, 1),
                "vocal_mid_energy_pct": round(vocal_energy * 100.0, 1),
                "high_sparkle_energy_pct": round(high_energy * 100.0, 1)
            },
            "percussive_transient_score": round(transient_score, 2),
            "vocal_detected": is_vocal_active,
            "active_triggers": triggers
        }

        self.state_history.append(chunk_telemetry)
        if len(self.state_history) > 50:
            self.state_history.pop(0)

        return chunk_telemetry

    def process_file_in_chunks(
        self,
        audio_path: str | Path,
        chunk_duration_sec: float = 1.0,
        max_chunks: int = 15
    ) -> Dict[str, Any]:
        """Convenience method to simulate a live streaming feed from an audio file."""
        source = validate_audio_path(audio_path)
        data, sr = load_audio(source)
        samples_per_chunk = int(sr * chunk_duration_sec)

        results = []
        num_chunks = min(max_chunks, max(1, len(data) // samples_per_chunk))

        for i in range(num_chunks):
            s_start = i * samples_per_chunk
            s_end = min(s_start + samples_per_chunk, len(data))
            chunk = data[s_start:s_end]
            res = self.analyze_chunk(chunk, sr=sr, chunk_index=i)
            results.append(res)

        return {
            "status": "success",
            "operation": "smartsplit_live_streaming_analysis",
            "source_file": source.name,
            "total_chunks_processed": len(results),
            "stream_telemetry": results,
            "summary": (
                f"Processed {len(results)} live audio chunks ({chunk_duration_sec}s each) from '{source.name}'. "
                f"Active triggers tracked: vocal entrances, beat drops, and dynamic buildups."
            )
        }
