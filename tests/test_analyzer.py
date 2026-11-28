"""
Unit tests for SmartSplit MusicAnalyzer.
Runs self-contained using synthetic audio signals.
"""

import sys
from pathlib import Path

package_root = Path(__file__).resolve().parent.parent
test_root = Path(__file__).resolve().parent
sys.path.insert(0, str(package_root))
sys.path.insert(0, str(test_root))

from smartsplit.analyzer import MusicAnalyzer
try:
    from synthetic_audio import create_synthetic_wav_file
except ImportError:
    from tests.synthetic_audio import create_synthetic_wav_file

def test_analyze():
    test_dir = package_root / "tests" / "test_fixtures"
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate deterministic synthetic multi-instrument mix
    test_wav = test_dir / "synthetic_mix.wav"
    create_synthetic_wav_file(test_wav, kind="mixed", duration=4.0)
    
    analyzer = MusicAnalyzer(sample_limit_seconds=10.0)
    result = analyzer.analyze(test_wav)

    print("=" * 60)
    print("SMARTSPLIT MUSIC ANALYZER TEST RESULT (SYNTHETIC)")
    print("=" * 60)
    print(f"File: {result['file_name']}")
    print(f"Duration: {result['audio_specs']['duration_formatted']} ({result['audio_specs']['duration_seconds']}s)")
    print(f"Tempo: {result['audio_specs']['estimated_bpm']} BPM")
    print(f"Dynamic Range: {result['audio_specs']['dynamic_range_db']} dB")
    print(f"Stereo Width: {result['mix_staging']['stereo_width']} (Mid: {result['mix_staging']['center_energy_pct']}%, Side: {result['mix_staging']['side_energy_pct']}%)")
    
    print("\n--- DETECTED INSTRUMENTS (HEURISTIC) ---")
    for inst in result['detected_instruments']:
        status = "PRESENT" if inst['detected'] else "ABSENT"
        score = inst.get('heuristic_score', inst.get('confidence'))
        print(f"[{status}] {inst['name']:25} | Score: {score:5.1f}% | Placement: {inst['mix_placement']}")
        print(f"        Evidence: {inst['acoustic_evidence']}")
        print(f"        Caveat:   {inst['caveat']}")
    
    print("\n--- FREQUENCY DISTRIBUTION ---")
    freqs = result['frequency_distribution']
    print(f"Sub-Bass: {freqs['sub_bass_pct']}% | Bass: {freqs['bass_pct']}% | Low-Mid: {freqs['low_mid_pct']}% | High-Mid: {freqs['high_mid_pct']}% | Air: {freqs['air_pct']}%")

    print("\n--- VOCAL SEPARABILITY & DIFFICULTY TIER ---")
    sep = result['vocal_separability']
    print(f"Difficulty Tier: {sep['difficulty_tier']}")
    print(f"Estimated Attenuation: {sep['estimated_attenuation']}")
    print(f"Recommended Method: {sep['recommended_method']}")
    print(f"Technical Notes: {sep['technical_details']}")
    print("\nSUMMARY:\n" + result['summary'])
    print("=" * 60)

    assert result['status'] == "success"
    assert len(result['detected_instruments']) >= 5
    assert "difficulty_tier" in sep
    assert "heuristic_score" in result['detected_instruments'][0]
    print("\n>>> ALL ANALYZER ASSERTIONS PASSED! <<<")

if __name__ == "__main__":
    test_analyze()
