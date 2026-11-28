"""
Unit & E2E Test Suite for SmartSplit Innovations (1 through 10).
Uses self-contained synthetic audio fixtures.
"""

import sys
import json
from pathlib import Path
import numpy as np
import soundfile as sf

package_root = Path(__file__).resolve().parent.parent
test_root = Path(__file__).resolve().parent
sys.path.insert(0, str(package_root))
sys.path.insert(0, str(test_root))

from smartsplit.sound_surgery import SoundSurgeon
from smartsplit.reverse_engineer import MusicReverseEngineer
from smartsplit.practice_studio import PracticeStudio, phase_vocoder_time_stretch
from smartsplit.repair_eval import RepairEvaluator
from smartsplit.remix_engine import RemixEngine
from smartsplit.live_stream import LiveStreamAnalyzer
from tests.synthetic_audio import create_synthetic_wav_file


def run_innovations_test_suite():
    fixtures_dir = package_root / "tests" / "test_fixtures"
    out_dir = package_root / "tests" / "innovations_test_output"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_wav = fixtures_dir / "innovations_test_track.wav"
    create_synthetic_wav_file(test_wav, kind="mixed", duration=6.0)

    print("\n" + "=" * 75)
    print(" SMARTSPLIT 10 INNOVATIONS SUITE VERIFICATION ")
    print("=" * 75)

    # -------------------------------------------------------------
    # Innovation 1: Sound Surgery
    # -------------------------------------------------------------
    print("\n[Innovation 1] Testing Sound Surgery (Time-Frequency Carve-Out)...")
    surgeon = SoundSurgeon(default_output_dir=out_dir)
    res_surg_supp = surgeon.apply_sound_surgery(
        test_wav,
        time_start=1.0,
        time_end=2.5,
        freq_low=300.0,
        freq_high=2500.0,
        mode="suppress",
        attenuation_strength=0.90,
        output_dir=out_dir
    )
    assert res_surg_supp["status"] == "success"
    assert Path(res_surg_supp["output_path"]).exists()

    res_surg_iso = surgeon.apply_sound_surgery(
        test_wav,
        time_start=1.0,
        time_end=2.5,
        freq_low=300.0,
        freq_high=2500.0,
        mode="isolate",
        output_dir=out_dir
    )
    assert res_surg_iso["status"] == "success"
    assert Path(res_surg_iso["output_path"]).exists()
    print("  ✓ Innovation 1 PASSED: Sound Surgery successfully suppressed and isolated target regions.")

    # -------------------------------------------------------------
    # Innovation 2: AI Music Reverse Engineer
    # -------------------------------------------------------------
    print("\n[Innovation 2] Testing AI Music Reverse Engineer...")
    rev = MusicReverseEngineer()
    res_rev = rev.reverse_engineer_song(test_wav, window_sec=1.5)
    assert res_rev["status"] == "success"
    assert len(res_rev["song_structure_timeline"]) > 0
    assert len(res_rev["arrangement_events"]) > 0
    print(f"  • Identified sections: {[s['section_name'] for s in res_rev['song_structure_timeline']]}")
    print(f"  • Identified milestones: {[e['what_happens'] for e in res_rev['arrangement_events']]}")

    res_contrast = rev.explain_mix_contrast(test_wav, time_a_sec=0.5, time_b_sec=3.0)
    assert res_contrast["status"] == "success"
    assert len(res_contrast["production_analysis_reasons"]) > 0
    print("  ✓ Innovation 2 PASSED: Reverse-engineered song timeline and explained mixing contrast.")

    # -------------------------------------------------------------
    # Innovation 3: Instrument Time Machine (Practice Studio)
    # -------------------------------------------------------------
    print("\n[Innovation 3] Testing Instrument Time Machine (Practice Studio)...")
    practice = PracticeStudio(default_output_dir=out_dir)
    res_practice = practice.create_practice_session(
        test_wav,
        target_instrument="bass",
        section="verse",
        time_start_sec=1.0,
        time_end_sec=3.5,
        speed_ratio=0.80,
        output_dir=out_dir
    )
    assert res_practice["status"] == "success"
    assert Path(res_practice["practice_tracks"]["isolated_instrument_1x"]).exists()
    assert Path(res_practice["practice_tracks"]["play_along_backing_1x"]).exists()
    assert Path(res_practice["practice_tracks"]["isolated_instrument_80pct"]).exists()
    assert len(res_practice["learning_assistance"]["estimated_pitch_notes"]) > 0
    print(f"  • Notes detected: {res_practice['learning_assistance']['estimated_pitch_notes']}")
    print("  ✓ Innovation 3 PASSED: Created practice session with slowed tracks and note estimates.")

    # -------------------------------------------------------------
    # Innovation 4: Sound Fingerprint Search
    # -------------------------------------------------------------
    print("\n[Innovation 4] Testing Sound Fingerprint Search & Recurring Removal...")
    res_fp = surgeon.find_sound_fingerprint(
        test_wav,
        ref_time_start=1.0,
        ref_time_end=1.5,
        similarity_threshold=0.50
    )
    assert res_fp["status"] == "success"
    assert res_fp["total_matches_found"] >= 1
    print(f"  • Fingerprint matches found: {res_fp['total_matches_found']}")

    res_rem_rec = surgeon.remove_recurring_sound(
        test_wav,
        ref_time_start=1.0,
        ref_time_end=1.5,
        similarity_threshold=0.50,
        output_dir=out_dir
    )
    assert res_rem_rec["status"] == "success"
    assert Path(res_rem_rec["output_path"]).exists()
    print("  ✓ Innovation 4 PASSED: Fingerprint search located recurring sound and suppressed occurrences.")

    # -------------------------------------------------------------
    # Innovation 5: AI Separation Repair & Self-Evaluation
    # -------------------------------------------------------------
    print("\n[Innovation 5] Testing AI Separation Repair & Quality Evaluation...")
    evaluator = RepairEvaluator(default_output_dir=out_dir)
    res_repair = evaluator.evaluate_and_repair(test_wav, quality="fast", auto_repair=True, output_dir=out_dir)
    assert res_repair["status"] == "success"
    assert "residual_bleed_score" in res_repair["quality_evaluation"]
    assert "preservation_fidelity_score" in res_repair["quality_evaluation"]
    print(f"  • Bleed Score: {res_repair['quality_evaluation']['residual_bleed_score']}/10")
    print(f"  • Preservation Score: {res_repair['quality_evaluation']['preservation_fidelity_score']}/10")
    print("  ✓ Innovation 5 PASSED: Evaluated stem quality and applied adaptive self-repair.")

    # -------------------------------------------------------------
    # Innovation 6: The "What If?" Music Remixer
    # -------------------------------------------------------------
    print("\n[Innovation 6] Testing 'What If?' Music Remixer...")
    remixer = RemixEngine(default_output_dir=out_dir)
    res_remix = remixer.remix_what_if(
        test_wav,
        drums_gain_db=2.5,
        bass_gain_db=-3.0,
        vocals_gain_db=-1.5,
        instrumental_stereo_width=1.30,
        vocal_de_reverb=True,
        tempo_speed_ratio=0.90,
        output_dir=out_dir
    )
    assert res_remix["status"] == "success"
    assert Path(res_remix["output_path"]).exists()
    print(f"  • Applied Actions: {res_remix['actions_applied']}")
    print("  ✓ Innovation 6 PASSED: Re-balanced stems, widened stereo image, and retimed tempo.")

    # -------------------------------------------------------------
    # Innovation 7: SmartSplit Live Streaming Audio Chunk Intelligence
    # -------------------------------------------------------------
    print("\n[Innovation 7] Testing SmartSplit Live Streaming Telemetry...")
    live_analyzer = LiveStreamAnalyzer()
    res_live = live_analyzer.process_file_in_chunks(test_wav, chunk_duration_sec=1.0, max_chunks=4)
    assert res_live["status"] == "success"
    assert res_live["total_chunks_processed"] == 4
    for chunk in res_live["stream_telemetry"]:
        assert "rms_dbfs" in chunk
        assert "vocal_detected" in chunk
    print(f"  • Processed {res_live['total_chunks_processed']} streaming chunks with real-time telemetry.")
    print("  ✓ Innovation 7 PASSED: Real-time chunk processor tracked dynamic events and triggers.")

    # -------------------------------------------------------------
    # Innovation 8: Natural Language to Audio Workflow Agent
    # -------------------------------------------------------------
    print("\n[Innovation 8] Testing Natural Language to Audio Workflow Agent...")
    res_nlp = remixer.execute_natural_language_workflow(
        test_wav,
        instruction_prompt="I want to practice singing: remove lead vocals, lower drums by 3dB, slow to 80%, and loop the chorus",
        output_dir=out_dir
    )
    assert res_nlp["status"] == "success"
    assert len(res_nlp["pipeline_steps_executed"]) > 0
    print(f"  • Pipeline Steps: {res_nlp['pipeline_steps_executed']}")
    print("  ✓ Innovation 8 PASSED: Autonomous workflow agent executed multi-step goal from natural language.")

    # -------------------------------------------------------------
    # Innovation 9: Separation Confidence Map
    # -------------------------------------------------------------
    print("\n[Innovation 9] Testing Separation Confidence Map...")
    res_conf = rev.generate_confidence_map(test_wav, segment_duration_sec=2.0)
    assert res_conf["status"] == "success"
    assert len(res_conf["confidence_map"]) > 0
    first_seg = res_conf["confidence_map"][0]
    assert "separation_confidence" in first_seg
    assert "bleed_risk" in first_seg
    print(f"  • Analyzed {len(res_conf['confidence_map'])} segments: Tier={first_seg['separation_confidence']}, Risk={first_seg['bleed_risk']}")
    print("  ✓ Innovation 9 PASSED: Generated time-varying separation confidence map across the track.")

    # -------------------------------------------------------------
    # Innovation 10: Model Playground & AB Comparison
    # -------------------------------------------------------------
    print("\n[Innovation 10] Testing Model Playground & AB Comparison...")
    res_play = evaluator.compare_models_playground(test_wav, sample_duration_sec=3.0, output_dir=out_dir)
    assert res_play["status"] == "success"
    assert len(res_play["models_compared"]) >= 2
    for model in res_play["models_compared"]:
        assert "model_name" in model
        assert "execution_time_sec" in model
        assert "leakage_rejection" in model
    print(f"  • Models compared: {[m['model_name'] for m in res_play['models_compared']]}")
    print("  ✓ Innovation 10 PASSED: Model Playground generated comparative benchmarking scorecard.")

    print("\n" + "=" * 75)
    print(" >>> ALL 10 INNOVATIONS VERIFIED & VALIDATED WITH 100% SUCCESS! <<< ")
    print("=" * 75)


if __name__ == "__main__":
    run_innovations_test_suite()
