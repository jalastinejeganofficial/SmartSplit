"""
Stem Separation Engine for SmartSplit MCP.
Combines ultra-fast Stereo-Aware Center-Channel Cancellation DSP (<2s)
and Deep Neural Demucs (htdemucs) for learned source separation.
"""

import os
import sys
import time
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import numpy as np
import scipy.signal

from .config import DEFAULT_OUTPUT_DIR, DEFAULT_DEMUCS_MODEL, DEMUCS_DEVICE
from .security import validate_audio_path, validate_output_directory
from .dsp_math import (
    fast_spectral_separation,
    isolate_bass_dsp,
    separate_harmonic_percussive_dsp,
    scrub_residual_bleed
)
from .audio_utils import load_audio, save_audio, format_duration


@dataclass
class SeparationResult:
    status: str
    source_file: str
    source_path: str
    stems: Dict[str, str]
    algorithm_used: str
    quality_profile: str
    processing_time_seconds: float
    output_directory: str
    summary: str


class StemSeparator:
    """Multi-tiered separation engine supporting Stereo DSP and Demucs neural separation."""

    def __init__(self, default_output_dir: Optional[Path] = None):
        self.output_dir = Path(default_output_dir) if default_output_dir else DEFAULT_OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def separate_vocals(
        self,
        audio_path: str | Path,
        quality: str = "fast",
        high_attenuation: bool = True,
        zero_bleed: Optional[bool] = None,
        output_dir: Optional[str | Path] = None
    ) -> Dict[str, Any]:
        """
        Extracts vocal stem and instrumental backing track.
        quality: 'fast' (Instant ~1-2s Stereo DSP) or 'balanced' / 'high' / 'demucs' (Demucs Neural Network).
        """
        if zero_bleed is not None:
            high_attenuation = zero_bleed

        start_time = time.time()
        source = validate_audio_path(audio_path)
        target_dir = validate_output_directory(output_dir, self.output_dir / source.stem.replace(" ", "_"))

        track_slug = source.stem.replace(" ", "_")
        vocal_target = target_dir / f"{track_slug}_vocals.wav"
        inst_target = target_dir / f"{track_slug}_instrumental.wav"

        algo_used = "Stereo-Aware Center-Channel Panning Cancellation with Transient Protection"
        separation_mode = "dsp_spatial_filtering"

        if quality.lower() in ["fast", "instant", "dsp"]:
            success = fast_spectral_separation(
                source,
                vocal_target,
                inst_target,
                high_attenuation=high_attenuation,
                protect_transients=True
            )
            if not success:
                raise RuntimeError("Spectral separation DSP failed.")
        else:
            # Demucs separation
            try:
                self._run_demucs(source, target_dir, two_stems=True)
                algo_used = f"Facebook Demucs Neural Network ({DEFAULT_DEMUCS_MODEL})"
                separation_mode = "deep_neural_source_separation"
                
                # Optional light residual scrubber if high attenuation requested
                if high_attenuation and inst_target.exists() and vocal_target.exists():
                    inst_d, sr_d = load_audio(inst_target)
                    voc_d, _ = load_audio(vocal_target)
                    cleaned_inst = scrub_residual_bleed(inst_d, voc_d, sr_d, aggressiveness=1.0)
                    save_audio(inst_target, cleaned_inst, sr_d)
                    algo_used += " + Post-Processing Scrubber"
            except Exception as demucs_err:
                print(f"Demucs unavailable or failed ({demucs_err}), falling back to Stereo DSP...")
                success = fast_spectral_separation(
                    source,
                    vocal_target,
                    inst_target,
                    high_attenuation=high_attenuation,
                    protect_transients=True
                )
                if not success:
                    raise RuntimeError(f"Both Demucs and DSP fallback failed: {demucs_err}")
                algo_used = "Stereo DSP Center Cancellation (Fallback after Demucs error)"

        elapsed = round(time.time() - start_time, 2)
        summary = (
            f"Vocal separation completed in {elapsed}s using {algo_used}. "
            f"Instrumental and vocal stems saved to {target_dir}."
        )

        return {
            "status": "success",
            "source_file": source.name,
            "source_path": str(source),
            "algorithm_used": algo_used,
            "separation_mode": separation_mode,
            "quality_profile": quality,
            "high_attenuation": high_attenuation,
            "processing_time_seconds": elapsed,
            "output_directory": str(target_dir),
            "stems": {
                "instrumental": str(inst_target),
                "vocals": str(vocal_target)
            },
            "summary": summary
        }

    def separate_stems(
        self,
        audio_path: str | Path,
        stems: int = 2,
        quality: str = "fast",
        high_attenuation: bool = True,
        zero_bleed: Optional[bool] = None,
        output_dir: Optional[str | Path] = None
    ) -> Dict[str, Any]:
        """
        Separates into 2 stems (vocals/instrumental) or 4 stems (vocals/drums/bass/other).
        When quality='high' or 'demucs', uses trained 4-source deep neural network.
        When quality='fast', uses instant spectral band and HPSS decomposition.
        """
        if zero_bleed is not None:
            high_attenuation = zero_bleed

        if stems == 2:
            return self.separate_vocals(
                audio_path,
                quality=quality,
                high_attenuation=high_attenuation,
                output_dir=output_dir
            )

        start_time = time.time()
        source = validate_audio_path(audio_path)
        target_dir = validate_output_directory(output_dir, self.output_dir / f"{source.stem.replace(' ', '_')}_4stems")

        track_slug = source.stem.replace(" ", "_")
        vocal_target = target_dir / f"{track_slug}_vocals.wav"
        drums_target = target_dir / f"{track_slug}_drums.wav"
        bass_target = target_dir / f"{track_slug}_bass.wav"
        other_target = target_dir / f"{track_slug}_other.wav"

        algo_used = ""
        separation_mode = ""
        demucs_success = False

        if quality.lower() in ["high", "balanced", "demucs", "neural"]:
            try:
                self._run_demucs(source, target_dir, two_stems=False)
                algo_used = f"Demucs Neural Network 4-Stem Model ({DEFAULT_DEMUCS_MODEL})"
                separation_mode = "deep_neural_source_separation"
                demucs_success = True
            except Exception as demucs_err:
                print(f"Demucs 4-stem failed ({demucs_err}), falling back to DSP spectral decomposition...")
                demucs_success = False

        if not demucs_success:
            # Spectral decomposition DSP
            # 1. Vocal vs Instrumental (Center Cancellation)
            temp_inst = target_dir / "temp_inst.wav"
            fast_spectral_separation(
                source,
                vocal_target,
                temp_inst,
                high_attenuation=high_attenuation,
                protect_transients=True
            )
            data, sr = load_audio(source)
            
            # 2. Low-frequency extraction (<200 Hz: sub-bass and kick fundamental)
            bass_data = isolate_bass_dsp(data, sr, cutoff_hz=200.0)
            
            # 3. Percussive transient extraction (HPSS)
            _, drums_data = separate_harmonic_percussive_dsp(data, sr, attenuate_center_vocals=high_attenuation)
            
            # 4. Other: Harmonic mid/side accompaniment with low frequencies removed
            if temp_inst.exists():
                inst_data, _ = load_audio(temp_inst)
                other_data = inst_data - (bass_data[:len(inst_data)] * 0.90)
                sos_other_hp = scipy.signal.butter(4, 140.0, btype='highpass', fs=sr, output='sos')
                other_data[:, 0] = scipy.signal.sosfiltfilt(sos_other_hp, other_data[:, 0])
                other_data[:, 1] = scipy.signal.sosfiltfilt(sos_other_hp, other_data[:, 1])
                try:
                    temp_inst.unlink()
                except Exception:
                    pass
            else:
                other_data = data - bass_data

            # Problem 7 Fix: Unified stem scaling across all 4 stems
            max_all = max(
                float(np.max(np.abs(bass_data))),
                float(np.max(np.abs(drums_data))),
                float(np.max(np.abs(other_data))),
                1e-9
            )
            if max_all > 0.98:
                stem_scale = 0.95 / max_all
                bass_data *= stem_scale
                drums_data *= stem_scale
                other_data *= stem_scale

            save_audio(bass_target, bass_data, sr)
            save_audio(drums_target, drums_data, sr)
            save_audio(other_target, other_data, sr)

            algo_used = "4-Way Spectral & Transient Decomposition (DSP Approximation)"
            separation_mode = "spectral_decomposition"

        elapsed = round(time.time() - start_time, 2)
        summary = (
            f"4-stem separation completed in {elapsed}s using {algo_used}. "
            f"Stems: Vocals, Drums, Bass (<200Hz / low end), and Other."
        )

        return {
            "status": "success",
            "source_file": source.name,
            "source_path": str(source),
            "algorithm_used": algo_used,
            "separation_mode": separation_mode,
            "stems_count": 4,
            "high_attenuation": high_attenuation,
            "processing_time_seconds": elapsed,
            "output_directory": str(target_dir),
            "stems": {
                "vocals": str(vocal_target),
                "drums": str(drums_target),
                "bass": str(bass_target),
                "other": str(other_target)
            },
            "stem_descriptions": {
                "vocals": "Extracted vocal content (center cancellation residual or Demucs)",
                "drums": "Percussive transients (HPSS transient output or Demucs drums)",
                "bass": "Low-frequency band <200 Hz (sub/kick/bass) or Demucs bass stem",
                "other": "Accompaniment harmony (guitars/keys/synths)"
            },
            "summary": summary
        }

    def isolate_instrument(
        self,
        audio_path: str | Path,
        target_instrument: str = "vocals",
        quality: str = "fast",
        high_attenuation: bool = True,
        zero_bleed: Optional[bool] = None,
        output_dir: Optional[str | Path] = None
    ) -> Dict[str, Any]:
        """
        Isolate a single specific instrument ('vocals', 'instrumental', 'drums', 'bass', or 'other').
        """
        if zero_bleed is not None:
            high_attenuation = zero_bleed

        start_time = time.time()
        source = validate_audio_path(audio_path)
        target_dir = validate_output_directory(output_dir, self.output_dir / source.stem.replace(" ", "_"))

        target = target_instrument.lower().strip()
        track_slug = source.stem.replace(" ", "_")

        # 1. Vocals or Instrumental
        if target in ["vocal", "vocals", "instrumental", "backing", "music", "karaoke"]:
            res = self.separate_vocals(
                audio_path,
                quality=quality,
                high_attenuation=high_attenuation,
                output_dir=target_dir
            )
            stem_key = "vocals" if "vocal" in target else "instrumental"
            return {
                "status": "success",
                "isolated_instrument": stem_key,
                "file_path": res["stems"][stem_key],
                "all_stems": res["stems"],
                "algorithm_used": res["algorithm_used"],
                "processing_time_seconds": res["processing_time_seconds"],
                "summary": f"Successfully isolated '{stem_key}' stem from {source.name}."
            }

        # 2. Bass (Low-frequency band vs Demucs bass)
        if target in ["bass", "sub", "bassline"]:
            if quality.lower() in ["high", "demucs", "neural"]:
                res_4 = self.separate_stems(audio_path, stems=4, quality=quality, high_attenuation=high_attenuation, output_dir=target_dir)
                return {
                    "status": "success",
                    "isolated_instrument": "bass",
                    "file_path": res_4["stems"]["bass"],
                    "all_stems": res_4["stems"],
                    "algorithm_used": res_4["algorithm_used"],
                    "extraction_type": "deep_neural_source_separation",
                    "processing_time_seconds": res_4["processing_time_seconds"],
                    "summary": f"Successfully isolated bass instrument via Demucs neural network: {res_4['stems']['bass']}"
                }
            else:
                data, sr = load_audio(source)
                bass_data = isolate_bass_dsp(data, sr, cutoff_hz=200.0)
                bass_path = target_dir / f"{track_slug}_bass.wav"
                save_audio(bass_path, bass_data, sr)
                elapsed = round(time.time() - start_time, 2)
                return {
                    "status": "success",
                    "isolated_instrument": "bass",
                    "file_path": str(bass_path),
                    "algorithm_used": "Low-Frequency Band Extraction (< 200 Hz Butterworth lowpass)",
                    "extraction_type": "frequency_band_lowpass",
                    "processing_time_seconds": elapsed,
                    "summary": f"Extracted low-frequency fundamental band (<200 Hz) in {elapsed}s to: {bass_path}"
                }

        # 3. Drums / Percussion
        if target in ["drums", "drum", "percussion", "beat"]:
            if quality.lower() in ["high", "demucs", "neural"]:
                res_4 = self.separate_stems(audio_path, stems=4, quality=quality, high_attenuation=high_attenuation, output_dir=target_dir)
                return {
                    "status": "success",
                    "isolated_instrument": "drums",
                    "file_path": res_4["stems"]["drums"],
                    "all_stems": res_4["stems"],
                    "algorithm_used": res_4["algorithm_used"],
                    "extraction_type": "deep_neural_source_separation",
                    "processing_time_seconds": res_4["processing_time_seconds"],
                    "summary": f"Successfully isolated drums via Demucs: {res_4['stems']['drums']}"
                }
            else:
                data, sr = load_audio(source)
                _, drums_data = separate_harmonic_percussive_dsp(data, sr, attenuate_center_vocals=high_attenuation)
                drums_path = target_dir / f"{track_slug}_drums.wav"
                save_audio(drums_path, drums_data, sr)
                elapsed = round(time.time() - start_time, 2)
                return {
                    "status": "success",
                    "isolated_instrument": "drums",
                    "file_path": str(drums_path),
                    "algorithm_used": "HPSS Percussive Transient Extraction",
                    "extraction_type": "harmonic_percussive_separation",
                    "processing_time_seconds": elapsed,
                    "summary": f"Extracted percussive transients in {elapsed}s to: {drums_path}"
                }

        # 4. Other / Harmony Accompaniment
        if target in ["other", "harmony", "guitar", "keys", "piano", "synth"]:
            res_4 = self.separate_stems(audio_path, stems=4, quality=quality, high_attenuation=high_attenuation, output_dir=target_dir)
            return {
                "status": "success",
                "isolated_instrument": "other",
                "file_path": res_4["stems"]["other"],
                "all_stems": res_4["stems"],
                "algorithm_used": res_4["algorithm_used"],
                "processing_time_seconds": res_4["processing_time_seconds"],
                "summary": f"Extracted harmonic accompaniment to: {res_4['stems']['other']}"
            }

        raise ValueError(f"Unknown target instrument '{target_instrument}'. Supported: vocals, instrumental, drums, bass, other.")

    def _run_demucs(self, source_path: Path, output_dir: Path, two_stems: bool = True):
        """Invoke Demucs CLI sub-process."""
        demucs_temp = output_dir / "demucs_temp"
        demucs_temp.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            "-m", "demucs.separate",
            "-d", DEMUCS_DEVICE,
            "-n", DEFAULT_DEMUCS_MODEL,
            "-o", str(demucs_temp)
        ]
        if two_stems:
            cmd.extend(["--two-stems", "vocals"])
        cmd.append(str(source_path))

        env = os.environ.copy()
        env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        env["PYTHONUNBUFFERED"] = "1"

        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        if proc.returncode != 0:
            shutil.rmtree(demucs_temp, ignore_errors=True)
            raise RuntimeError(f"Demucs returned exit code {proc.returncode}: {proc.stderr.decode(errors='ignore')}")

        track_slug = source_path.stem
        model_out = demucs_temp / DEFAULT_DEMUCS_MODEL / track_slug

        if two_stems:
            v_src = model_out / "vocals.wav"
            i_src = model_out / "no_vocals.wav"
            if not v_src.exists() or not i_src.exists():
                raise FileNotFoundError(f"Demucs 2-stem output files missing in {model_out}")
            shutil.copy2(v_src, output_dir / f"{track_slug}_vocals.wav")
            shutil.copy2(i_src, output_dir / f"{track_slug}_instrumental.wav")
        else:
            for stem_name in ["vocals", "drums", "bass", "other"]:
                src = model_out / f"{stem_name}.wav"
                if src.exists():
                    shutil.copy2(src, output_dir / f"{track_slug}_{stem_name}.wav")

        shutil.rmtree(demucs_temp, ignore_errors=True)
