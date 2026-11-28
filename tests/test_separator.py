"""
Unit tests for SmartSplit StemSeparator.
Runs self-contained using synthetic audio signals and verifies linear reconstruction.
"""

import sys
import numpy as np
import soundfile as sf
from pathlib import Path

package_root = Path(__file__).resolve().parent.parent
test_root = Path(__file__).resolve().parent
sys.path.insert(0, str(package_root))
sys.path.insert(0, str(test_root))

from smartsplit.separator import StemSeparator
try:
    from synthetic_audio import create_synthetic_wav_file
except ImportError:
    from tests.synthetic_audio import create_synthetic_wav_file

def test_separate():
    test_dir = package_root / "tests" / "test_fixtures"
    output_dir = package_root / "tests" / "test_output"
    test_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_wav = test_dir / "synthetic_mix_sep.wav"
    create_synthetic_wav_file(test_wav, kind="mixed", duration=4.0)

    separator = StemSeparator(default_output_dir=output_dir)

    print("=" * 60)
    print("TESTING FAST STEREO DSP VOCAL SEPARATION")
    print("=" * 60)
    result = separator.separate_vocals(test_wav, quality="fast", output_dir=output_dir)

    print(f"Status: {result['status']}")
    print(f"Processing Time: {result['processing_time_seconds']}s")
    print(f"Algorithm: {result['algorithm_used']}")
    print(f"Instrumental Stem: {result['stems']['instrumental']}")
    print(f"Vocal Stem: {result['stems']['vocals']}")

    inst_file = Path(result['stems']['instrumental'])
    vocal_file = Path(result['stems']['vocals'])
    assert inst_file.exists(), "Instrumental WAV file was not created!"
    assert vocal_file.exists(), "Vocal WAV file was not created!"

    # Verify Problem 7: Linear Reconstruction O * scale = I + V
    orig_data, sr = sf.read(str(test_wav), dtype='float32')
    inst_data, _ = sf.read(str(inst_file), dtype='float32')
    voc_data, _ = sf.read(str(vocal_file), dtype='float32')

    min_len = min(len(orig_data), len(inst_data), len(voc_data))
    reconstruction = inst_data[:min_len] + voc_data[:min_len]
    
    # Calculate scale factor between original and reconstruction
    max_orig = np.max(np.abs(orig_data[:min_len]))
    max_rec = np.max(np.abs(reconstruction))
    scale_ratio = max_rec / (max_orig + 1e-9)
    
    # If unified scaling was applied, orig_data * scale_ratio should equal reconstruction
    diff = (orig_data[:min_len] * scale_ratio) - reconstruction
    rms_error = np.sqrt(np.mean(diff ** 2))
    print(f"Linear Reconstruction RMS Error: {rms_error:.6f}")
    assert rms_error < 0.05, f"Reconstruction error too high: {rms_error}"
    print("[PASS] Problem 7 Verified: Shared scaling preserves linear stem relationship.")

    print("\n=" * 60)
    print("TESTING 4-STEM SPECTRAL DECOMPOSITION")
    print("=" * 60)
    res_4 = separator.separate_stems(test_wav, stems=4, quality="fast", output_dir=output_dir)
    assert res_4["status"] == "success"
    assert "vocals" in res_4["stems"]
    assert "drums" in res_4["stems"]
    assert "bass" in res_4["stems"]
    assert "other" in res_4["stems"]
    for stem_name, path_str in res_4["stems"].items():
        assert Path(path_str).exists(), f"Stem {stem_name} file missing"
    print("[PASS] 4-stem decomposition generated all 4 stems.")

    print("\n=" * 60)
    print("TESTING INSTRUMENT ISOLATION (BASS)")
    print("=" * 60)
    iso_result = separator.isolate_instrument(test_wav, target_instrument="bass", quality="fast", output_dir=output_dir)
    print(f"Isolated: {iso_result['isolated_instrument']}")
    print(f"Extraction Type: {iso_result['extraction_type']}")
    print(f"Path: {iso_result['file_path']}")
    assert Path(iso_result['file_path']).exists()
    assert iso_result['extraction_type'] == "frequency_band_lowpass"

    print("\n>>> ALL SEPARATOR ASSERTIONS PASSED! <<<")

if __name__ == "__main__":
    test_separate()
