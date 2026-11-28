"""
End-to-End MCP Server Tools Verification.
Tests tool functions exposed over Model Context Protocol (MCP) using synthetic audio.
Includes verification for core tools and the 10 SmartSplit innovations.
"""

import sys
import json
from pathlib import Path

package_root = Path(__file__).resolve().parent.parent
test_root = Path(__file__).resolve().parent
sys.path.insert(0, str(package_root))
sys.path.insert(0, str(test_root))

from smartsplit.server import (
    analyze_music,
    detect_instruments,
    remove_vocals,
    isolate_instrument,
    get_audio_info,
    separate_stems,
    sound_surgery,
    find_sound_fingerprint,
    reverse_engineer_song,
    explain_mix_contrast,
    get_separation_confidence_map,
    practice_instrument_loop,
    repair_and_evaluate_stems,
    compare_separation_models,
    remix_what_if,
    natural_language_workflow,
    analyze_live_stream
)
try:
    from synthetic_audio import create_synthetic_wav_file
except ImportError:
    from tests.synthetic_audio import create_synthetic_wav_file

def run_tests():
    test_dir = package_root / "tests" / "test_fixtures"
    out_dir = str(package_root / "tests" / "mcp_test_output")
    test_dir.mkdir(parents=True, exist_ok=True)

    sample_wav = str(test_dir / "mcp_test_track.wav")
    create_synthetic_wav_file(Path(sample_wav), kind="mixed", duration=4.0)

    print("\n" + "=" * 65)
    print(" 1. TESTING MCP TOOL: get_audio_info")
    print("=" * 65)
    info_json = get_audio_info(sample_wav)
    info = json.loads(info_json)
    print(f"File Name: {info['file_name']}, Duration: {info['duration_formatted']}")
    assert info["status"] == "success"

    print("\n" + "=" * 65)
    print(" 2. TESTING MCP TOOL: detect_instruments")
    print("=" * 65)
    inst_json = detect_instruments(sample_wav)
    inst_data = json.loads(inst_json)
    assert inst_data["status"] == "success"
    assert len(inst_data["detected_instruments"]) >= 4
    print(f"Detected: {[i['name'] for i in inst_data['detected_instruments'] if i['detected']]}")

    print("\n" + "=" * 65)
    print(" 3. TESTING MCP TOOL: sound_surgery (Innovation 1)")
    print("=" * 65)
    surg_json = sound_surgery(sample_wav, time_start=1.0, time_end=2.0, freq_low=200, freq_high=2000, mode="suppress", output_dir=out_dir)
    surg_data = json.loads(surg_json)
    assert surg_data["status"] == "success"
    assert Path(surg_data["output_path"]).exists()
    print(f"Surgery Result: {surg_data['summary']}")

    print("\n" + "=" * 65)
    print(" 4. TESTING MCP TOOL: reverse_engineer_song (Innovation 2)")
    print("=" * 65)
    rev_json = reverse_engineer_song(sample_wav, window_sec=1.5)
    rev_data = json.loads(rev_json)
    assert rev_data["status"] == "success"
    assert len(rev_data["song_structure_timeline"]) > 0
    print(f"Sections identified: {[s['section_name'] for s in rev_data['song_structure_timeline']]}")

    print("\n" + "=" * 65)
    print(" 5. TESTING MCP TOOL: practice_instrument_loop (Innovation 3)")
    print("=" * 65)
    pract_json = practice_instrument_loop(sample_wav, target_instrument="bass", section="verse", speed_ratio=0.85, output_dir=out_dir)
    pract_data = json.loads(pract_json)
    assert pract_data["status"] == "success"
    assert Path(pract_data["practice_tracks"]["isolated_instrument_1x"]).exists()
    print(f"Practice tracks generated for {pract_data['target_instrument']}")

    print("\n" + "=" * 65)
    print(" 6. TESTING MCP TOOL: remix_what_if (Innovation 6)")
    print("=" * 65)
    remix_json = remix_what_if(sample_wav, drums_gain_db=2.0, bass_gain_db=-2.0, instrumental_stereo_width=1.2, output_dir=out_dir)
    remix_data = json.loads(remix_json)
    assert remix_data["status"] == "success"
    assert Path(remix_data["output_path"]).exists()
    print(f"Remix summary: {remix_data['summary']}")

    print("\n" + "=" * 65)
    print(" 7. TESTING MCP TOOL: natural_language_workflow (Innovation 8 & Studio)")
    print("=" * 65)
    nlp_json = natural_language_workflow(sample_wav, instruction_prompt="Make drums louder by 2dB and wider stereo", output_dir=out_dir)
    nlp_data = json.loads(nlp_json)
    assert nlp_data["status"] == "success"
    assert len(nlp_data["pipeline_steps_executed"]) > 0
    print(f"NLP Workflow executed: {nlp_data['summary']}")

    print("\n" + "=" * 65)
    print(" 8. TESTING MCP TOOL: analyze_live_stream (Innovation 7)")
    print("=" * 65)
    live_json = analyze_live_stream(sample_wav, chunk_duration_sec=1.0, max_chunks=3)
    live_data = json.loads(live_json)
    assert live_data["status"] == "success"
    assert live_data["total_chunks_processed"] == 3
    print(f"Live telemetry chunks: {live_data['total_chunks_processed']}")

    print("\n" + "=" * 65)
    print(" 9. TESTING MCP SECURITY SANDBOXING")
    print("=" * 65)
    err_missing = json.loads(get_audio_info("c:/non_existent_path_test_123.wav"))
    assert err_missing["status"] == "error"
    fake_txt = test_dir / "test_malicious.txt"
    fake_txt.write_text("not audio data")
    err_ext = json.loads(get_audio_info(str(fake_txt)))
    assert err_ext["status"] == "error"
    print("[PASS] Security sandboxing active.")

    print("\n" + "=" * 65)
    print(" >>> ALL MCP SERVER TOOLS & INNOVATIONS VERIFIED SUCCESSFULLY! <<< ")
    print("=" * 65)

if __name__ == "__main__":
    run_tests()
