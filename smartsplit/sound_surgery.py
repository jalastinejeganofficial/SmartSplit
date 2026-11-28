"""
Sound Surgery & Spectral Fingerprint Search Engine for SmartSplit.
Innovation 1 & Innovation 4:
  - Select and carve out or isolate specific time-frequency regions from the spectrogram.
  - Extract acoustic fingerprints and search for recurring sounds, riffs, or vocal phrases.
  - Batch-suppress recurring sound motifs across an entire track.
"""

from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import scipy.signal
import soundfile as sf

from .audio_utils import load_audio, save_audio, format_duration
from .security import validate_audio_path, validate_output_directory
from .config import DEFAULT_OUTPUT_DIR


class SoundSurgeon:
    """Spectral sound surgery and acoustic pattern search engine."""

    def __init__(self, default_output_dir: Optional[Path] = None):
        self.output_dir = Path(default_output_dir) if default_output_dir else DEFAULT_OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def apply_sound_surgery(
        self,
        audio_path: str | Path,
        time_start: float,
        time_end: float,
        freq_low: float = 20.0,
        freq_high: float = 20000.0,
        mode: str = "suppress",  # 'suppress' or 'isolate'
        attenuation_strength: float = 0.90,  # 0.0 (no change) to 1.0 (complete notch)
        smooth_edge_ms: float = 25.0,
        output_dir: Optional[str | Path] = None
    ) -> Dict[str, Any]:
        """
        Innovation 1 — Sound Surgery:
        Surgically removes or isolates a specific sound defined by its time and frequency bounds.
        Applies a smooth 2D Hann window taper to prevent audible phase clicks or edge discontinuities.
        """
        source = validate_audio_path(audio_path)
        target_dir = validate_output_directory(output_dir, self.output_dir / "sound_surgery")
        data, sr = load_audio(source)
        
        orig_len = len(data)
        duration_sec = orig_len / float(sr)
        
        time_start = max(0.0, min(float(time_start), duration_sec))
        time_end = max(time_start + 0.01, min(float(time_end), duration_sec))
        freq_low = max(0.0, min(float(freq_low), sr / 2.0))
        freq_high = max(freq_low + 10.0, min(float(freq_high), sr / 2.0))
        attenuation_strength = max(0.0, min(float(attenuation_strength), 1.0))

        nperseg = 2048
        noverlap = 1536
        hop = nperseg - noverlap

        # Process each channel
        channels_processed = []
        is_stereo = (data.ndim == 2)
        channels = [data[:, 0], data[:, 1]] if is_stereo else [data]

        for ch in channels:
            f, t, Zxx = scipy.signal.stft(ch, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary='zeros')
            
            # Find time and frequency indices
            t_mask = (t >= time_start) & (t <= time_end)
            f_mask = (f >= freq_low) & (f <= freq_high)
            
            # Create 2D surgical attenuation mask (default 1.0 = pass-through)
            mask = np.ones_like(Zxx, dtype=np.float32)
            
            # Compute smooth transition weights along time and frequency
            if np.any(t_mask) and np.any(f_mask):
                t_indices = np.where(t_mask)[0]
                f_indices = np.where(f_mask)[0]
                
                # 2D Hann-tapered attenuation matrix
                t_window = np.hanning(len(t_indices)) if len(t_indices) > 2 else np.ones(len(t_indices))
                f_window = np.hanning(len(f_indices)) if len(f_indices) > 2 else np.ones(len(f_indices))
                window_2d = np.outer(f_window, t_window).astype(np.float32)
                
                # Attenuation scaling: target depth = (1.0 - attenuation_strength)
                atten_patch = 1.0 - (window_2d * attenuation_strength)
                
                if mode.lower() == "isolate":
                    # Invert mask: silence outside, keep target sound inside
                    iso_mask = np.zeros_like(Zxx, dtype=np.float32)
                    iso_mask[np.ix_(f_indices, t_indices)] = window_2d
                    mask = iso_mask
                else:
                    # Suppress mode
                    mask[np.ix_(f_indices, t_indices)] = atten_patch

            Z_surgical = Zxx * mask
            _, rec = scipy.signal.istft(Z_surgical, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary='zeros')
            channels_processed.append(rec[:orig_len])

        if is_stereo:
            out_audio = np.column_stack(channels_processed).astype(np.float32)
        else:
            out_audio = channels_processed[0].astype(np.float32)

        # Master gain preservation
        max_p = np.max(np.abs(out_audio))
        if max_p > 0.98:
            out_audio = out_audio * (0.95 / max_p)

        mode_slug = "isolated" if mode.lower() == "isolate" else "cleaned"
        out_filename = f"{source.stem}_surgery_{mode_slug}_{int(time_start*1000)}ms_{int(time_end*1000)}ms.wav"
        out_path = target_dir / out_filename
        save_audio(out_path, out_audio, sr)

        return {
            "status": "success",
            "operation": "sound_surgery",
            "mode": mode,
            "source_file": source.name,
            "output_path": str(out_path),
            "surgical_bounds": {
                "time_start_sec": round(time_start, 3),
                "time_end_sec": round(time_end, 3),
                "duration_sec": round(time_end - time_start, 3),
                "freq_low_hz": round(freq_low, 1),
                "freq_high_hz": round(freq_high, 1),
                "attenuation_percentage": round(attenuation_strength * 100.0, 1)
            },
            "summary": (
                f"Surgically {mode}ed sound in '{source.name}' from {time_start:.2f}s to {time_end:.2f}s "
                f"({freq_low:.0f}Hz - {freq_high:.0f}Hz) with {attenuation_strength*100:.0f}% strength. "
                f"Result saved to {out_path.name}."
            )
        }

    def find_sound_fingerprint(
        self,
        audio_path: str | Path,
        ref_time_start: float,
        ref_time_end: float,
        freq_low: float = 60.0,
        freq_high: float = 14000.0,
        similarity_threshold: float = 0.65
    ) -> Dict[str, Any]:
        """
        Innovation 4 — Sound Fingerprint Search:
        Extracts a reference acoustic spectral embedding from [ref_time_start, ref_time_end],
        and scans across the entire song to find all matching occurrences (recurring riffs,
        repeated vocal phrases, recurring drum fills, or sound motifs).
        """
        source = validate_audio_path(audio_path)
        data, sr = load_audio(source)
        orig_len = len(data)
        duration_sec = orig_len / float(sr)

        mono = (data[:, 0] + data[:, 1]) * 0.5 if data.ndim == 2 else data

        nperseg = 1024
        noverlap = 768
        hop = nperseg - noverlap

        f, t, Zxx = scipy.signal.stft(mono, fs=sr, nperseg=nperseg, noverlap=noverlap)
        mag = np.abs(Zxx)
        # Log-magnitude compression for acoustic stability
        mag_log = np.log1p(mag * 10.0)

        # Slice frequency bands
        f_mask = (f >= freq_low) & (f <= freq_high)
        mag_filtered = mag_log[f_mask, :]

        # Slice template patch
        t_ref_mask = (t >= ref_time_start) & (t <= ref_time_end)
        if not np.any(t_ref_mask):
            raise ValueError(f"Reference time window {ref_time_start}s - {ref_time_end}s is out of range.")

        template = mag_filtered[:, t_ref_mask]
        t_len = template.shape[1]
        if t_len < 2:
            raise ValueError("Reference time window too short. Minimum duration is ~100ms.")

        # Normalize template
        eps = 1e-8
        t_norm = (template - np.mean(template)) / (np.std(template) + eps)

        # Cross-correlation across spectrogram frames
        total_frames = mag_filtered.shape[1]
        similarity_curve = np.zeros(max(0, total_frames - t_len))

        for i in range(len(similarity_curve)):
            patch = mag_filtered[:, i:i + t_len]
            p_norm = (patch - np.mean(patch)) / (np.std(patch) + eps)
            # Pearson correlation coefficient across 2D matrix
            corr = float(np.mean(t_norm * p_norm))
            similarity_curve[i] = max(0.0, corr)

        # Peak detection in similarity curve
        min_distance_frames = max(1, int(t_len * 0.8))
        peaks, props = scipy.signal.find_peaks(
            similarity_curve,
            height=similarity_threshold,
            distance=min_distance_frames
        )

        occurrences = []
        target_duration = ref_time_end - ref_time_start

        for peak_idx in peaks:
            score = float(similarity_curve[peak_idx])
            start_sec = float(t[peak_idx])
            end_sec = start_sec + target_duration
            occurrences.append({
                "time_start_sec": round(start_sec, 2),
                "time_end_sec": round(end_sec, 2),
                "time_start_formatted": format_duration(start_sec),
                "similarity_score": round(score * 100.0, 1),
                "is_reference": abs(start_sec - ref_time_start) < 0.25
            })

        # Sort by timestamp
        occurrences.sort(key=lambda x: x["time_start_sec"])

        return {
            "status": "success",
            "operation": "sound_fingerprint_search",
            "source_file": source.name,
            "reference_window": {
                "time_start_sec": round(ref_time_start, 2),
                "time_end_sec": round(ref_time_end, 2),
                "duration_sec": round(target_duration, 2),
                "freq_range_hz": [round(freq_low, 1), round(freq_high, 1)]
            },
            "total_matches_found": len(occurrences),
            "similarity_threshold_used": similarity_threshold,
            "occurrences": occurrences,
            "summary": (
                f"Found {len(occurrences)} acoustic occurrence(s) matching reference "
                f"({ref_time_start:.2f}s - {ref_time_end:.2f}s) in '{source.name}'."
            )
        }

    def remove_recurring_sound(
        self,
        audio_path: str | Path,
        ref_time_start: float,
        ref_time_end: float,
        freq_low: float = 60.0,
        freq_high: float = 14000.0,
        similarity_threshold: float = 0.65,
        attenuation_strength: float = 0.85,
        output_dir: Optional[str | Path] = None
    ) -> Dict[str, Any]:
        """
        Combines Fingerprint Search + Sound Surgery:
        Locates all recurring instances of a selected sound and surgically suppresses them.
        """
        source = validate_audio_path(audio_path)
        target_dir = validate_output_directory(output_dir, self.output_dir / "recurring_removed")

        # 1. Find all occurrences
        matches = self.find_sound_fingerprint(
            source,
            ref_time_start=ref_time_start,
            ref_time_end=ref_time_end,
            freq_low=freq_low,
            freq_high=freq_high,
            similarity_threshold=similarity_threshold
        )

        occurrences = matches["occurrences"]
        if not occurrences:
            return {
                "status": "warning",
                "message": "No matching sound occurrences found to remove.",
                "occurrences_removed": 0
            }

        # 2. Sequentially apply surgery or apply combined multi-region mask
        data, sr = load_audio(source)
        orig_len = len(data)
        is_stereo = (data.ndim == 2)
        channels = [data[:, 0], data[:, 1]] if is_stereo else [data]

        nperseg = 2048
        noverlap = 1536
        channels_processed = []

        for ch in channels:
            f, t, Zxx = scipy.signal.stft(ch, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary='zeros')
            f_mask = (f >= freq_low) & (f <= freq_high)
            f_indices = np.where(f_mask)[0]
            f_window = np.hanning(len(f_indices)) if len(f_indices) > 2 else np.ones(len(f_indices))

            mask = np.ones_like(Zxx, dtype=np.float32)

            for occ in occurrences:
                t_start = occ["time_start_sec"]
                t_end = occ["time_end_sec"]
                t_mask = (t >= t_start) & (t <= t_end)
                if np.any(t_mask) and len(f_indices) > 0:
                    t_indices = np.where(t_mask)[0]
                    t_window = np.hanning(len(t_indices)) if len(t_indices) > 2 else np.ones(len(t_indices))
                    window_2d = np.outer(f_window, t_window).astype(np.float32)
                    atten_patch = 1.0 - (window_2d * attenuation_strength)
                    mask[np.ix_(f_indices, t_indices)] = np.minimum(
                        mask[np.ix_(f_indices, t_indices)], atten_patch
                    )

            Z_clean = Zxx * mask
            _, rec = scipy.signal.istft(Z_clean, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary='zeros')
            channels_processed.append(rec[:orig_len])

        if is_stereo:
            out_audio = np.column_stack(channels_processed).astype(np.float32)
        else:
            out_audio = channels_processed[0].astype(np.float32)

        out_path = target_dir / f"{source.stem}_recurring_removed.wav"
        save_audio(out_path, out_audio, sr)

        return {
            "status": "success",
            "operation": "remove_recurring_sound",
            "source_file": source.name,
            "output_path": str(out_path),
            "occurrences_removed_count": len(occurrences),
            "occurrences": occurrences,
            "summary": (
                f"Surgically suppressed {len(occurrences)} recurring sound instances across '{source.name}'. "
                f"Result saved to {out_path.name}."
            )
        }
