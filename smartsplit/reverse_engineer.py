"""
AI Music Reverse Engineer & Separation Confidence Map Engine.
Innovation 2 & Innovation 9:
  - Reverse-engineers arrangement timeline: tracks instrument entries, dynamic shifts, and structural sections.
  - Explains production and mixing differences (e.g. 'Why does the chorus sound bigger than the verse?').
  - Generates time-varying separation confidence maps across the entire song.
"""

from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import scipy.signal

from .audio_utils import load_audio, format_duration
from .security import validate_audio_path


class MusicReverseEngineer:
    """Acoustic arrangement reverse engineering and structural analyzer."""

    def reverse_engineer_song(
        self,
        audio_path: str | Path,
        window_sec: float = 2.0
    ) -> Dict[str, Any]:
        """
        Innovation 2 — AI Music Reverse Engineer:
        Analyzes the arrangement timeline, instrument entries, energy dynamics,
        and song sections (Intro, Verse, Chorus, Break, Outro).
        """
        source = validate_audio_path(audio_path)
        data, sr = load_audio(source)
        orig_len = len(data)
        duration_sec = orig_len / float(sr)

        is_stereo = (data.ndim == 2)
        left = data[:, 0] if is_stereo else data
        right = data[:, 1] if is_stereo else data
        mid = (left + right) * 0.5
        side = (left - right) * 0.5

        # Split into uniform analysis windows
        window_samples = int(sr * window_sec)
        num_windows = max(1, orig_len // window_samples)

        window_metrics = []
        eps = 1e-12

        for i in range(num_windows):
            s_start = i * window_samples
            s_end = min(s_start + window_samples, orig_len)
            chunk_m = mid[s_start:s_end]
            chunk_s = side[s_start:s_end]

            t_sec = i * window_sec
            t_fmt = format_duration(t_sec)

            # RMS & Dynamic Level
            rms_m = float(np.sqrt(np.mean(chunk_m ** 2) + eps))
            rms_s = float(np.sqrt(np.mean(chunk_s ** 2) + eps))
            rms_total = np.sqrt(rms_m ** 2 + rms_s ** 2 + eps)
            rms_db = round(float(20.0 * np.log10(rms_total + eps)), 1)

            # Stereo width
            width = round(float(rms_s / (rms_m + rms_s + eps)), 3)

            # Spectral features
            fft = np.abs(np.fft.rfft(chunk_m))
            freqs = np.fft.rfftfreq(len(chunk_m), 1.0 / sr)
            tot_power = np.sum(fft ** 2) + eps

            # Frequency band energies
            sub_energy = float(np.sum(fft[freqs < 120] ** 2) / tot_power)
            mid_energy = float(np.sum(fft[(freqs >= 200) & (freqs <= 3500)] ** 2) / tot_power)
            air_energy = float(np.sum(fft[freqs > 6000] ** 2) / tot_power)

            # Transient activity
            diff = np.diff(chunk_m)
            transient_val = float(np.std(diff) / (np.mean(np.abs(chunk_m)) + eps))

            window_metrics.append({
                "window_idx": i,
                "time_sec": round(t_sec, 2),
                "time_formatted": t_fmt,
                "rms_db": rms_db,
                "stereo_width": width,
                "sub_energy": sub_energy,
                "mid_energy": mid_energy,
                "air_energy": air_energy,
                "transient_val": transient_val
            })

        # Classify sections and identify instrument entrances
        timeline_events = []
        sections = []

        all_rms = [w["rms_db"] for w in window_metrics]
        max_rms = max(all_rms)
        min_rms = min(all_rms)
        rms_range = max(1.0, max_rms - min_rms)

        drums_active_globally = False
        vocals_active_globally = False
        bass_active_globally = False

        for idx, w in enumerate(window_metrics):
            norm_rms = (w["rms_db"] - min_rms) / rms_range
            t_sec = w["time_sec"]
            t_fmt = w["time_formatted"]

            # Section Heuristic
            if idx == 0 or t_sec < duration_sec * 0.12:
                sec_name = "Intro"
            elif norm_rms > 0.75:
                sec_name = "Chorus / Dynamic Climax"
            elif norm_rms > 0.50:
                sec_name = "Verse / Build-up"
            elif t_sec > duration_sec * 0.88:
                sec_name = "Outro"
            else:
                sec_name = "Verse"

            # Check instrument entrance events
            events_here = []
            if idx == 0:
                events_here.append("Track opens (Intro)")

            if not bass_active_globally and w["sub_energy"] > 0.18 and w["rms_db"] > -30:
                bass_active_globally = True
                events_here.append("Bass & sub frequencies enter")

            if not drums_active_globally and w["transient_val"] > 1.8 and w["rms_db"] > -28:
                drums_active_globally = True
                events_here.append("Drums & rhythm section drop in")

            if not vocals_active_globally and w["mid_energy"] > 0.35 and w["stereo_width"] < 0.35 and w["rms_db"] > -26:
                vocals_active_globally = True
                events_here.append("Lead vocal presence emerges")

            if norm_rms > 0.85 and idx > 2:
                events_here.append("High-energy section / Chorus peak (maximum harmonic density)")

            if events_here:
                timeline_events.append({
                    "time": t_fmt,
                    "time_sec": t_sec,
                    "what_happens": "; ".join(events_here)
                })

            # Append to section timeline
            if not sections or sections[-1]["section_name"] != sec_name:
                sections.append({
                    "section_name": sec_name,
                    "start_time": t_fmt,
                    "start_sec": t_sec,
                    "end_time": t_fmt,
                    "end_sec": t_sec + window_sec,
                    "intensity": "High" if norm_rms > 0.75 else ("Medium" if norm_rms > 0.4 else "Low")
                })
            else:
                sections[-1]["end_time"] = format_duration(t_sec + window_sec)
                sections[-1]["end_sec"] = round(t_sec + window_sec, 2)

        return {
            "status": "success",
            "operation": "reverse_engineer_arrangement",
            "source_file": source.name,
            "duration_formatted": format_duration(duration_sec),
            "duration_seconds": round(duration_sec, 2),
            "song_structure_timeline": sections,
            "arrangement_events": timeline_events,
            "summary": (
                f"Reverse-engineered '{source.name}' ({format_duration(duration_sec)}). "
                f"Identified {len(sections)} structural sections and {len(timeline_events)} major arrangement milestones."
            )
        }

    def explain_mix_contrast(
        self,
        audio_path: str | Path,
        time_a_sec: Optional[float] = None,
        time_b_sec: Optional[float] = None,
        section_a_name: str = "Verse",
        section_b_name: str = "Chorus"
    ) -> Dict[str, Any]:
        """
        Innovation 2 — Music Learning / Production Analysis:
        Answers 'Why does this chorus sound bigger than the verse?'
        Directly measures and contrasts acoustic metrics between two song sections.
        """
        source = validate_audio_path(audio_path)
        data, sr = load_audio(source)
        duration_sec = len(data) / float(sr)

        # Auto-detect sections if times not provided
        if time_a_sec is None or time_b_sec is None:
            overview = self.reverse_engineer_song(source)
            sections = overview["song_structure_timeline"]
            
            # Find verse and chorus
            v_secs = [s for s in sections if "verse" in s["section_name"].lower()]
            c_secs = [s for s in sections if "chorus" in s["section_name"].lower()]

            t_a = v_secs[0]["start_sec"] if v_secs else (duration_sec * 0.2)
            t_b = c_secs[0]["start_sec"] if c_secs else (duration_sec * 0.5)
        else:
            t_a = float(time_a_sec)
            t_b = float(time_b_sec)

        span = 6.0 # 6-second analysis window
        s_a_start = int(t_a * sr)
        s_a_end = min(s_a_start + int(span * sr), len(data))
        s_b_start = int(t_b * sr)
        s_b_end = min(s_b_start + int(span * sr), len(data))

        chunk_a = data[s_a_start:s_a_end]
        chunk_b = data[s_b_start:s_b_end]

        def get_profile(chunk):
            eps = 1e-12
            l = chunk[:, 0] if chunk.ndim == 2 else chunk
            r = chunk[:, 1] if chunk.ndim == 2 else chunk
            m = (l + r) * 0.5
            s = (l - r) * 0.5
            rms_tot = float(np.sqrt(np.mean(chunk ** 2) + eps))
            rms_s = float(np.sqrt(np.mean(s ** 2) + eps))
            rms_m = float(np.sqrt(np.mean(m ** 2) + eps))
            width = float(rms_s / (rms_m + rms_s + eps))

            fft = np.abs(np.fft.rfft(m))
            freqs = np.fft.rfftfreq(len(m), 1.0 / sr)
            tot_p = np.sum(fft ** 2) + eps

            sub = float(np.sum(fft[freqs < 120] ** 2) / tot_p * 100.0)
            high_mid = float(np.sum(fft[(freqs >= 1000) & (freqs <= 4000)] ** 2) / tot_p * 100.0)
            air = float(np.sum(fft[freqs > 6000] ** 2) / tot_p * 100.0)

            return {
                "rms_db": round(20.0 * np.log10(rms_tot + eps), 1),
                "stereo_width": round(width, 3),
                "sub_bass_pct": round(sub, 1),
                "high_mid_pct": round(high_mid, 1),
                "air_pct": round(air, 1)
            }

        prof_a = get_profile(chunk_a)
        prof_b = get_profile(chunk_b)

        loudness_diff_db = round(prof_b["rms_db"] - prof_a["rms_db"], 1)
        width_increase_pct = round((prof_b["stereo_width"] - prof_a["stereo_width"]) * 100.0, 1)
        air_diff_pct = round(prof_b["air_pct"] - prof_a["air_pct"], 1)
        sub_diff_pct = round(prof_b["sub_bass_pct"] - prof_a["sub_bass_pct"], 1)

        reasons = []
        if loudness_diff_db > 1.5:
            reasons.append(f"Higher Overall Loudness: Section B is +{loudness_diff_db} dB louder than Section A.")
        if width_increase_pct > 3.0:
            reasons.append(f"Wider Stereo Arrangement: Stereo field expands by +{width_increase_pct}% (wider panned guitars/backing harmonies).")
        if air_diff_pct > 1.0:
            reasons.append(f"Increased High-Frequency Energy: Upper sparkle (+{air_diff_pct}%) from cymbals, vocal air, or open hi-hats.")
        if sub_diff_pct > 1.5:
            reasons.append(f"Stronger Low-End Foundation: Sub-bass and kick energy increase by +{sub_diff_pct}%.")
        if not reasons:
            reasons.append("Similar acoustic energy density between both selected sections.")

        explanation = (
            f"Why does {section_b_name} sound bigger than {section_a_name}?\n" +
            "\n".join([f"• {r}" for r in reasons])
        )

        return {
            "status": "success",
            "operation": "explain_mix_contrast",
            "source_file": source.name,
            "section_a": {
                "name": section_a_name,
                "timestamp": format_duration(t_a),
                "metrics": prof_a
            },
            "section_b": {
                "name": section_b_name,
                "timestamp": format_duration(t_b),
                "metrics": prof_b
            },
            "acoustic_differentials": {
                "loudness_increase_db": loudness_diff_db,
                "stereo_width_increase_pct": width_increase_pct,
                "sub_bass_change_pct": sub_diff_pct,
                "air_sparkle_change_pct": air_diff_pct
            },
            "production_analysis_reasons": reasons,
            "explanation": explanation
        }

    def generate_confidence_map(
        self,
        audio_path: str | Path,
        segment_duration_sec: float = 4.0
    ) -> Dict[str, Any]:
        """
        Innovation 9 — Separation Confidence Map:
        Calculates time-varying separation difficulty throughout the entire song.
        Identifies why specific segments (e.g. dense chorus vs dry verse) present separation challenges.
        """
        source = validate_audio_path(audio_path)
        data, sr = load_audio(source)
        orig_len = len(data)
        duration_sec = orig_len / float(sr)

        is_stereo = (data.ndim == 2)
        left = data[:, 0] if is_stereo else data
        right = data[:, 1] if is_stereo else data

        seg_samples = int(sr * segment_duration_sec)
        num_segs = max(1, orig_len // seg_samples)

        confidence_map = []
        nperseg = 2048
        noverlap = 1536
        eps = 1e-9

        for i in range(num_segs):
            s_start = i * seg_samples
            s_end = min(s_start + seg_samples, orig_len)
            chunk_l = left[s_start:s_end]
            chunk_r = right[s_start:s_end]

            t_start = i * segment_duration_sec
            t_end = min(t_start + segment_duration_sec, duration_sec)

            if len(chunk_l) < 1024:
                continue

            # Compute mid/side and vocal centering in this segment
            f, t, Z_L = scipy.signal.stft(chunk_l, fs=sr, nperseg=nperseg, noverlap=noverlap)
            _, _, Z_R = scipy.signal.stft(chunk_r, fs=sr, nperseg=nperseg, noverlap=noverlap)

            mag_L = np.abs(Z_L)
            mag_R = np.abs(Z_R)
            cross = 2.0 * np.abs(Z_L * np.conj(Z_R))
            denom = (mag_L ** 2) + (mag_R ** 2) + eps
            gamma = cross / denom

            pdiff = np.abs(np.angle(Z_L) - np.angle(Z_R))
            pdiff = np.minimum(pdiff, 2 * np.pi - pdiff)
            vocal_pan = gamma * np.clip(np.cos(pdiff * 0.5), 0.0, 1.0)

            vocal_mask = (f >= 150) & (f <= 4000)
            centering = float(np.mean(vocal_pan[vocal_mask, :])) if np.any(vocal_mask) else 0.5

            # Side energy ratio (reverb / width)
            side = (chunk_l - chunk_r) * 0.5
            mid = (chunk_l + chunk_r) * 0.5
            width = float(np.sum(side ** 2) / (np.sum(mid ** 2) + np.sum(side ** 2) + eps))

            # Determine confidence tier
            if centering > 0.68 and width > 0.12:
                tier = "High"
                score = round(centering * 92.0, 1)
                issue = "Clean center localization with clear stereo accompaniment."
                risk = "Low"
            elif centering > 0.50:
                tier = "Medium"
                score = round(centering * 78.0, 1)
                issue = "Moderate stereo reverb tail or subtle backing harmony spread."
                risk = "Moderate"
            elif width < 0.08:
                tier = "Low"
                score = 35.0
                issue = "Mono or narrow mix; center-cancellation has high bleed risk. Demucs recommended."
                risk = "High"
            else:
                tier = "Low"
                score = 45.0
                issue = "Dense polyphonic overlap or wide stereo vocal doubling in chorus."
                risk = "High"

            confidence_map.append({
                "time_start_sec": round(t_start, 2),
                "time_end_sec": round(t_end, 2),
                "time_range": f"{format_duration(t_start)} - {format_duration(t_end)}",
                "separation_confidence": tier,
                "confidence_score": score,
                "bleed_risk": risk,
                "acoustic_factors": issue
            })

        return {
            "status": "success",
            "operation": "separation_confidence_map",
            "source_file": source.name,
            "duration_formatted": format_duration(duration_sec),
            "total_segments_analyzed": len(confidence_map),
            "confidence_map": confidence_map,
            "summary": (
                f"Generated separation confidence map for '{source.name}' across {len(confidence_map)} segments. "
                f"Identifies high-confidence verses vs challenging dense polyphonic sections."
            )
        }
