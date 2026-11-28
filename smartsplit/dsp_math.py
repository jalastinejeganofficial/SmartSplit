"""
Mathematical Digital Signal Processing (DSP) Engine.
Implements high-attenuation STFT Center-Channel Panning Cancellation,
Stereo Side-Channel De-Reverberation, Percussive Transient Protection,
Frequency-Band Extraction, and Harmonic/Percussive Separation.

Accurately balances vocal suppression while protecting centered percussion
(kick, snare) and maintaining linear sample-accurate reconstruction:
Original(t) * scale = Instrumental(t) + Vocal(t).
"""

import numpy as np
import scipy.signal
import scipy.ndimage
import soundfile as sf
from pathlib import Path
from typing import Tuple, Dict, Optional


def fast_spectral_separation(
    input_audio_path: Path,
    out_vocal_path: Path,
    out_inst_path: Path,
    high_attenuation: bool = True,
    zero_bleed: Optional[bool] = None,
    protect_transients: bool = True,
    strict_reconstruction: bool = True
) -> bool:
    """
    Stereo-Aware Center-Channel Panning Cancellation with Active De-Reverberation
    and Percussive Transient Protection.
    
    Acoustic Principles:
      1. Vocal Center Localization: Identifies in-phase, equal-amplitude components (100 Hz - 12 kHz).
      2. Transient Rhythm Protection: Protects centered drum attacks (kick/snare) from hollowing out.
      3. Sub-Bass Preservation: 100% preservation of low frequencies (<100 Hz).
      4. Linear Reconstruction: Guarantees Original * scale = Instrumental + Vocal with shared gain.
    """
    if zero_bleed is not None:
        high_attenuation = zero_bleed

    try:
        data, sr = sf.read(str(input_audio_path), dtype='float32')
        if data.ndim == 1:
            data = np.column_stack([data, data])
            
        orig_len = len(data)
        left = data[:, 0]
        right = data[:, 1]
        
        # High-resolution STFT (2048 points, 75% overlap for artifact-free phase reconstruction)
        nperseg = 2048
        noverlap = 1536
        
        f, t, Zxx_L = scipy.signal.stft(left, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary='zeros')
        _, _, Zxx_R = scipy.signal.stft(right, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary='zeros')
        
        # Mid (Center/Mono) and Side (Stereo Difference) transformation
        mid = (Zxx_L + Zxx_R) * 0.5
        side = (Zxx_L - Zxx_R) * 0.5
        
        # Frequency Bands
        # - Sub-Bass / Kick fundamental punch: < 100 Hz (rhythm section, non-vocal fundamental)
        # - Vocal Formant / Body Band: 100 Hz to 12,000 Hz
        # - Ultra-High Air: > 12,000 Hz
        mask_sub_bass = (f < 100)
        mask_vocal_freq = (f >= 100) & (f <= 12000)
        mask_air = (f > 12000)
        
        eps = 1e-9
        mag_L = np.abs(Zxx_L)
        mag_R = np.abs(Zxx_R)
        mag_mid = np.abs(mid)
        
        # Panning Coherence
        cross_term = 2.0 * np.abs(Zxx_L * np.conj(Zxx_R))
        total_energy = (mag_L ** 2) + (mag_R ** 2) + eps
        gamma = np.clip(cross_term / total_energy, 0.0, 1.0)
        
        # Phase alignment factor: penalize bins where L and R are in-phase
        phase_L = np.angle(Zxx_L)
        phase_R = np.angle(Zxx_R)
        phase_diff = np.abs(phase_L - phase_R)
        phase_diff = np.minimum(phase_diff, 2 * np.pi - phase_diff) # Wrap to [0, pi]
        in_phase_weight = np.clip(np.cos(phase_diff * 0.5), 0.0, 1.0)
        
        # Joint center vocal localization index
        vocal_pan_index = gamma * in_phase_weight
        
        # Problem 3 Fix: Percussive Transient Protection
        # Protects centered snare hits, kick punch, and percussive attacks from being hollowed out
        transient_protection_mask = np.zeros_like(mag_mid)
        if protect_transients and mag_mid.shape[1] > 2:
            flux = np.maximum(0.0, np.diff(mag_mid, axis=1))
            flux = np.pad(flux, ((0, 0), (1, 0)), mode='edge')
            onset_env = np.sum(flux, axis=0)
            onset_peak = np.max(onset_env) + eps
            onset_norm = np.clip(onset_env / onset_peak, 0.0, 1.0)
            # Apply transient protection weight in broadband bins
            transient_protection_mask = np.tile(onset_norm, (len(f), 1)) * 0.35
        
        # Suppression Matrix
        gate_thresh = 0.22 if high_attenuation else 0.38
        soft_lower = 0.06
        
        vocal_active = (vocal_pan_index >= gate_thresh) & mask_vocal_freq[:, None]
        soft_zone = (vocal_pan_index < gate_thresh) & (vocal_pan_index > soft_lower) & mask_vocal_freq[:, None]
        
        # 1. Mid-Channel Muting Mask with Transient Protection
        mid_mask = np.ones_like(vocal_pan_index)
        mid_mask[vocal_active] = 0.02 if high_attenuation else 0.08
        mid_mask[soft_zone] = np.maximum(
            0.02,
            (gate_thresh - vocal_pan_index[soft_zone]) / (gate_thresh - soft_lower)
        ) ** 2.5
        
        # Relax mid muting during percussive transients to preserve rhythm punch
        if protect_transients:
            mid_mask = np.maximum(mid_mask, transient_protection_mask)
            mid_mask = np.clip(mid_mask, 0.0, 1.0)
        
        # 2. Stereo Side-Channel De-Reverberation Mask
        side_mask = np.ones_like(vocal_pan_index)
        if high_attenuation:
            side_mask[vocal_active] = 0.15 # Attenuate side reverb without destroying acoustic ambiance
            side_mask[soft_zone] = 0.45
        
        # 3. Frequency Domain Instrumental Reconstruction
        inst_mid = mid * mid_mask
        inst_side = side * side_mask
        
        inst_L_stft = inst_side + inst_mid
        inst_R_stft = -inst_side + inst_mid
        
        # Sub-bass rhythm protection (< 100 Hz)
        inst_L_stft[mask_sub_bass, :] = Zxx_L[mask_sub_bass, :]
        inst_R_stft[mask_sub_bass, :] = Zxx_R[mask_sub_bass, :]
        
        # Ultra-high ambient air above 12,000 Hz
        inst_L_stft[mask_air, :] = Zxx_L[mask_air, :] * 0.95
        inst_R_stft[mask_air, :] = Zxx_R[mask_air, :] * 0.95
        
        # 4. Inverse STFT to Time Domain
        _, inst_L = scipy.signal.istft(inst_L_stft, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary='zeros')
        _, inst_R = scipy.signal.istft(inst_R_stft, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary='zeros')
        
        min_len = min(orig_len, len(inst_L), len(inst_R))
        instrumental = np.column_stack([inst_L[:min_len], inst_R[:min_len]])
        
        # 5. Extract Vocal Stem via Exact Sample-Accurate Subtraction:
        # Original = Instrumental + Vocal  =>  Vocal = Original - Instrumental
        orig_aligned = data[:min_len]
        vocals = orig_aligned - instrumental
        
        # Problem 7 Fix: Shared Unified Master Normalization
        # Prevents phase/loudness mismatch and strictly preserves Original * scale = Instrumental + Vocal
        max_peak = max(float(np.max(np.abs(instrumental))), float(np.max(np.abs(vocals))), 1e-9)
        if max_peak > 0.98:
            scale = 0.95 / max_peak
            instrumental = instrumental * scale
            vocals = vocals * scale
            
        out_vocal_path.parent.mkdir(parents=True, exist_ok=True)
        out_inst_path.parent.mkdir(parents=True, exist_ok=True)
        
        sf.write(str(out_inst_path), instrumental, sr, subtype='PCM_16')
        sf.write(str(out_vocal_path), vocals, sr, subtype='PCM_16')
        
        return True
    except Exception as e:
        print(f"Error in spectral separation: {e}")
        return False


def isolate_bass_dsp(data: np.ndarray, sr: int, cutoff_hz: float = 200.0) -> np.ndarray:
    """
    Extracts low-frequency spectral band (< cutoff_hz) using an 8th-order Butterworth filter
    and steep spectral stopband.
    
    Acoustic Note:
      This is a low-frequency band filter (< 200 Hz), which extracts low-end energy including
      bass guitar, synth bass, kick drum sub-punch, and low piano notes.
      For true instrument-specific bass source separation, Demucs neural model is recommended.
    """
    is_stereo = (data.ndim == 2)
    mono_bass = (data[:, 0] + data[:, 1]) * 0.5 if is_stereo else data
    
    # 8th-order Butterworth low-pass filter (-48dB/octave rolloff)
    sos = scipy.signal.butter(8, cutoff_hz, btype='lowpass', fs=sr, output='sos')
    filtered = scipy.signal.sosfiltfilt(sos, mono_bass)
    
    # FFT Stopband: steep attenuation above cutoff_hz + 30Hz
    nperseg = 2048
    noverlap = 1536
    f, t, Zxx = scipy.signal.stft(filtered, fs=sr, nperseg=nperseg, noverlap=noverlap)
    brickwall_mask = (f <= (cutoff_hz + 30.0))
    Zxx[~brickwall_mask, :] = 0.0
    
    _, pure_bass = scipy.signal.istft(Zxx, fs=sr, nperseg=nperseg, noverlap=noverlap)
    min_len = min(len(data), len(pure_bass))
    
    pure_bass = pure_bass[:min_len].astype(np.float32)
    if is_stereo:
        return np.column_stack([pure_bass, pure_bass])
    return pure_bass


def separate_harmonic_percussive_dsp(
    data: np.ndarray,
    sr: int,
    kernel_time_ms: float = 250.0,
    kernel_freq_hz: float = 500.0,
    attenuate_center_vocals: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separates the mix into:
      - Harmonic components (continuous tonal content: basslines, guitars, synths)
      - Percussive components (transient attacks: drums, kicks, snares, cymbals)
    
    When attenuate_center_vocals=True, applies a center-vocal rejection mask to reduce
    vocal plosives in the percussive transient output.
    """
    nperseg = 1024
    noverlap = 768
    
    is_stereo = (data.ndim == 2)
    left = data[:, 0] if is_stereo else data
    right = data[:, 1] if is_stereo else data
    orig_len = len(left)
    
    harm_channels = []
    perc_channels = []
    
    # Compute center vocal localization if stereo
    vocal_mask = None
    if is_stereo and attenuate_center_vocals:
        f_mid, _, Z_L = scipy.signal.stft(left, fs=sr, nperseg=nperseg, noverlap=noverlap)
        _, _, Z_R = scipy.signal.stft(right, fs=sr, nperseg=nperseg, noverlap=noverlap)
        eps = 1e-9
        cross = 2.0 * np.abs(Z_L * np.conj(Z_R))
        denom = np.abs(Z_L)**2 + np.abs(Z_R)**2 + eps
        pdiff = np.abs(np.angle(Z_L) - np.angle(Z_R))
        pdiff = np.minimum(pdiff, 2 * np.pi - pdiff)
        vpan = (cross / denom) * np.clip(np.cos(pdiff * 0.5), 0.0, 1.0)
        vocal_freqs = (f_mid >= 150) & (f_mid <= 6000)
        vocal_mask = (vpan > 0.40) & vocal_freqs[:, None]
    
    for ch in [left, right] if is_stereo else [left]:
        f, t, Zxx = scipy.signal.stft(ch, fs=sr, nperseg=nperseg, noverlap=noverlap)
        mag = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        dt = (nperseg - noverlap) / sr
        df = sr / nperseg
        time_filter_len = max(3, int(kernel_time_ms / 1000.0 / dt))
        if time_filter_len % 2 == 0:
            time_filter_len += 1
            
        freq_filter_len = max(3, int(kernel_freq_hz / df))
        if freq_filter_len % 2 == 0:
            freq_filter_len += 1
            
        # Fast 1D uniform filtering along time (harmonic) and frequency (percussive)
        H_mag = scipy.ndimage.uniform_filter1d(mag, size=time_filter_len, axis=1)
        P_mag = scipy.ndimage.uniform_filter1d(mag, size=freq_filter_len, axis=0)
        
        eps = 1e-8
        mask_H = (H_mag ** 2) / ((H_mag ** 2) + (P_mag ** 2) + eps)
        mask_P = 1.0 - mask_H
        
        if vocal_mask is not None:
            mask_P[vocal_mask] *= 0.15
        
        Zxx_H = (mag * mask_H) * np.exp(1j * phase)
        Zxx_P = (mag * mask_P) * np.exp(1j * phase)
        
        _, rec_H = scipy.signal.istft(Zxx_H, fs=sr, nperseg=nperseg, noverlap=noverlap)
        _, rec_P = scipy.signal.istft(Zxx_P, fs=sr, nperseg=nperseg, noverlap=noverlap)
        
        harm_channels.append(rec_H[:orig_len])
        perc_channels.append(rec_P[:orig_len])
        
    if is_stereo:
        harmonic = np.column_stack(harm_channels).astype(np.float32)
        percussive = np.column_stack(perc_channels).astype(np.float32)
    else:
        harmonic = harm_channels[0].astype(np.float32)
        percussive = perc_channels[0].astype(np.float32)
        
    return harmonic, percussive


def scrub_residual_bleed(
    target_stem: np.ndarray,
    bleed_reference: np.ndarray,
    sr: int,
    aggressiveness: float = 1.2
) -> np.ndarray:
    """
    Adaptive Cross-Spectral Subtraction Filter.
    Reduces residual bleed from a known reference stem using soft Wiener masking.
    """
    nperseg = 2048
    noverlap = 1536
    
    is_stereo = (target_stem.ndim == 2)
    left_t = target_stem[:, 0] if is_stereo else target_stem
    right_t = target_stem[:, 1] if is_stereo else target_stem
    
    left_b = bleed_reference[:, 0] if is_stereo else bleed_reference
    right_b = bleed_reference[:, 1] if is_stereo else bleed_reference
    
    orig_len = len(left_t)
    cleaned_channels = []
    
    for t_ch, b_ch in zip([left_t, right_t] if is_stereo else [left_t],
                           [left_b, right_b] if is_stereo else [left_b]):
        f, t, Z_t = scipy.signal.stft(t_ch, fs=sr, nperseg=nperseg, noverlap=noverlap)
        _, _, Z_b = scipy.signal.stft(b_ch, fs=sr, nperseg=nperseg, noverlap=noverlap)
        
        mag_t = np.abs(Z_t)
        mag_b = np.abs(Z_b)
        phase_t = np.angle(Z_t)
        
        eps = 1e-9
        clean_mag = np.maximum(0.0, mag_t - (mag_b * aggressiveness * 0.3))
        mask = (clean_mag / (mag_t + eps)) ** 1.8
        mask = np.clip(mask, 0.05, 1.0)
        
        Z_clean = (mag_t * mask) * np.exp(1j * phase_t)
        _, rec = scipy.signal.istft(Z_clean, fs=sr, nperseg=nperseg, noverlap=noverlap)
        cleaned_channels.append(rec[:orig_len])
        
    if is_stereo:
        cleaned = np.column_stack(cleaned_channels).astype(np.float32)
    else:
        cleaned = cleaned_channels[0].astype(np.float32)
        
    return cleaned
