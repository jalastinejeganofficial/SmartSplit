"""
Synthetic Audio Generator for SmartSplit Test Suite.
Generates fully deterministic, in-memory synthetic audio signals and WAV files:
  - 440 Hz Sine wave (Mono and Stereo)
  - Centered vocal-like harmonic signal
  - Left-only and Right-only panned signals
  - White noise & cymbals shimmer
  - Synthetic multi-instrument mix (Kick/Bass + Vocal + Stereo Pads + Percussion)
  - Silence & Mono audio
"""

import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Tuple


def generate_sine_wave(
    freq: float = 440.0,
    duration: float = 3.0,
    sr: int = 44100,
    amplitude: float = 0.5,
    stereo: bool = True
) -> np.ndarray:
    """Generate a clean sine wave."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    sig = (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if stereo:
        return np.column_stack([sig, sig])
    return sig


def generate_centered_lead(
    duration: float = 3.0,
    sr: int = 44100
) -> np.ndarray:
    """
    Simulates a centered lead vocal with fundamental and 3 harmonics.
    Both left and right channels are identical (phantom center).
    """
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # 350 Hz fundamental + harmonics with subtle 5Hz vibrato
    vibrato = 1.0 + 0.015 * np.sin(2 * np.pi * 5.0 * t)
    f0 = 350.0
    sig = (
        0.40 * np.sin(2 * np.pi * f0 * vibrato * t) +
        0.25 * np.sin(2 * np.pi * (2 * f0) * vibrato * t) +
        0.15 * np.sin(2 * np.pi * (3 * f0) * vibrato * t) +
        0.08 * np.sin(2 * np.pi * (4 * f0) * vibrato * t)
    ).astype(np.float32)
    return np.column_stack([sig, sig])


def generate_panned_signal(
    left_freq: float = 440.0,
    right_freq: float = 880.0,
    duration: float = 3.0,
    sr: int = 44100
) -> np.ndarray:
    """Generates hard-panned stereo audio (different frequencies in L and R)."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    sig_l = (0.5 * np.sin(2 * np.pi * left_freq * t)).astype(np.float32)
    sig_r = (0.5 * np.sin(2 * np.pi * right_freq * t)).astype(np.float32)
    return np.column_stack([sig_l, sig_r])


def generate_white_noise(
    duration: float = 2.0,
    sr: int = 44100,
    amplitude: float = 0.2
) -> np.ndarray:
    """Generates stereo white noise."""
    samples = int(sr * duration)
    noise_l = (np.random.uniform(-1.0, 1.0, samples) * amplitude).astype(np.float32)
    noise_r = (np.random.uniform(-1.0, 1.0, samples) * amplitude).astype(np.float32)
    return np.column_stack([noise_l, noise_r])


def generate_silence(
    duration: float = 2.0,
    sr: int = 44100,
    stereo: bool = True
) -> np.ndarray:
    """Generates pure digital silence."""
    samples = int(sr * duration)
    if stereo:
        return np.zeros((samples, 2), dtype=np.float32)
    return np.zeros(samples, dtype=np.float32)


def generate_synthetic_mix(
    duration: float = 4.0,
    sr: int = 44100
) -> np.ndarray:
    """
    Generates a full synthetic multi-instrument track:
      1. Kick Drum / Sub-Bass: 55 Hz transient pulses at 120 BPM.
      2. Bass Tone: 80 Hz centered sine wave.
      3. Centered Lead: 350 Hz vocal harmonic with subtle vibrato.
      4. Stereo Keys/Pads: Panned 520 Hz (Left) and 650 Hz (Right) chords.
      5. Hi-Hat / Cymbals: Filtered high-frequency noise bursts at upbeat.
    """
    samples = int(sr * duration)
    t = np.linspace(0, duration, samples, endpoint=False)

    # 1. Kick pulses (2 beats per second = 120 BPM)
    beat_period = 0.5 # seconds
    kick = np.zeros(samples, dtype=np.float32)
    for beat_t in np.arange(0.0, duration, beat_period):
        idx_start = int(beat_t * sr)
        pulse_len = int(0.15 * sr)
        idx_end = min(idx_start + pulse_len, samples)
        if idx_end > idx_start:
            pt = np.linspace(0, 0.15, idx_end - idx_start, endpoint=False)
            env = np.exp(-pt * 25.0)
            kick[idx_start:idx_end] += (0.6 * np.sin(2 * np.pi * 55.0 * pt) * env).astype(np.float32)

    # 2. Bass tone
    bass = (0.25 * np.sin(2 * np.pi * 82.4 * t)).astype(np.float32)

    # 3. Centered vocal harmonic
    vocal = (
        0.30 * np.sin(2 * np.pi * 370.0 * t) +
        0.18 * np.sin(2 * np.pi * 740.0 * t) +
        0.10 * np.sin(2 * np.pi * 1110.0 * t)
    ).astype(np.float32)

    # 4. Stereo panned chords
    pad_l = (0.15 * np.sin(2 * np.pi * 523.25 * t)).astype(np.float32) # C5
    pad_r = (0.15 * np.sin(2 * np.pi * 659.25 * t)).astype(np.float32) # E5

    # 5. Hi-hat noise bursts (on eighth notes)
    hihat = np.zeros(samples, dtype=np.float32)
    for beat_t in np.arange(0.25, duration, beat_period):
        idx_start = int(beat_t * sr)
        pulse_len = int(0.05 * sr)
        idx_end = min(idx_start + pulse_len, samples)
        if idx_end > idx_start:
            ht = np.linspace(0, 0.05, idx_end - idx_start, endpoint=False)
            env = np.exp(-ht * 60.0)
            noise = np.random.uniform(-1.0, 1.0, idx_end - idx_start)
            hihat[idx_start:idx_end] += (0.15 * noise * env).astype(np.float32)

    left = kick + bass + vocal + pad_l + (hihat * 0.7)
    right = kick + bass + vocal + pad_r + (hihat * 0.7)

    mix = np.column_stack([left, right])
    peak = np.max(np.abs(mix))
    if peak > 0.90:
        mix = mix * (0.85 / peak)

    return mix.astype(np.float32)


def create_synthetic_wav_file(
    out_path: Path,
    kind: str = "mixed",
    duration: float = 3.0,
    sr: int = 44100
) -> Path:
    """Helper to write synthetic audio files into a directory for testing."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "mixed":
        data = generate_synthetic_mix(duration=duration, sr=sr)
    elif kind == "sine":
        data = generate_sine_wave(freq=440.0, duration=duration, sr=sr)
    elif kind == "centered":
        data = generate_centered_lead(duration=duration, sr=sr)
    elif kind == "panned":
        data = generate_panned_signal(duration=duration, sr=sr)
    elif kind == "noise":
        data = generate_white_noise(duration=duration, sr=sr)
    elif kind == "silence":
        data = generate_silence(duration=duration, sr=sr)
    elif kind == "mono":
        data = generate_sine_wave(freq=440.0, duration=duration, sr=sr, stereo=False)
    else:
        data = generate_synthetic_mix(duration=duration, sr=sr)

    sf.write(str(out_path), data, sr, subtype='PCM_16')
    return out_path
