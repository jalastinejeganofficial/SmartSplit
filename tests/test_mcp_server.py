"""
End-to-End MCP Server Tools Verification.
Tests tool functions exposed over Model Context Protocol (MCP) using synthetic audio.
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
    separate_stems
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
    create_synthetic_wav_file(Path(sample_wav), kind="mixed", duration=3.5)

    print("\n" + "=" * 65)
    print(" 1. TESTING MCP TOOL: get_audio_info")
    print("=" * 65)
    info_json = get_audio_info(sample_wav)
    info = json.loads(info_json)
    print(f"File Name: {info['file_name']}")
    print(f"Duration: {info['duration_formatted']} ({info['duration_seconds']}s)")
    print(f"Channels: {info['channels']}, Sample Rate: {info['sample_rate']}Hz")
    print(f"Peak: {info['peak_dbfs']} dBFS, RMS: {info['rms_dbfs']} dBFS")
    assert info["status"] == "success"

    print("\n" + "=" * 65)
    print(" 2. TESTING MCP TOOL: detect_instruments")
    print("=" * 65)
    inst_json = detect_instruments(sample_wav)
    inst_data = json.loads(inst_json)
    print(f"Summary: {inst_data['summary']}")
    for inst in inst_data['detected_instruments']:
        print(f"  • {inst['name']:25}: {inst['heuristic_score']:5.1f}% [{inst['prominence']}]")
    assert inst_data["status"] == "success"
    assert len(inst_data["detected_instruments"]) >= 4

    print("\n" + "=" * 65)
    print(" 3. TESTING MCP TOOL: analyze_music")
    print("=" * 65)
    analysis_json = analyze_music(sample_wav, sample_limit_seconds=10.0)
    analysis = json.loads(analysis_json)
    print(f"Difficulty Tier: {analysis['vocal_separability']['difficulty_tier']}")
    print(f"Estimated Attenuation: {analysis['vocal_separability']['estimated_attenuation']}")
    print(f"Recommended Separation: {analysis['vocal_separability']['recommended_method']}")
    assert analysis["status"] == "success"
    assert "difficulty_tier" in analysis["vocal_separability"]

    print("\n" + "=" * 65)
    print(" 4. TESTING MCP TOOL: remove_vocals (Fast Stereo DSP)")
    print("=" * 65)
    vocal_json = remove_vocals(sample_wav, quality="fast", output_dir=out_dir)
    vocal_res = json.loads(vocal_json)
    print(f"Status: {vocal_res['status']}")
    print(f"Processing Time: {vocal_res['processing_time_seconds']}s")
    print(f"Instrumental Path: {vocal_res['stems']['instrumental']}")
    print(f"Vocals Path: {vocal_res['stems']['vocals']}")
    assert vocal_res["status"] == "success"
    assert Path(vocal_res["stems"]["instrumental"]).exists()
    assert Path(vocal_res["stems"]["vocals"]).exists()

    print("\n" + "=" * 65)
    print(" 5. TESTING MCP TOOL: isolate_instrument (Bass)")
    print("=" * 65)
    bass_json = isolate_instrument(sample_wav, instrument="bass", quality="fast", output_dir=out_dir)
    bass_res = json.loads(bass_json)
    print(f"Isolated: {bass_res['isolated_instrument']}")
    print(f"Extraction Type: {bass_res['extraction_type']}")
    print(f"Path: {bass_res['file_path']}")
    assert bass_res["status"] == "success"
    assert Path(bass_res["file_path"]).exists()

    print("\n" + "=" * 65)
    print(" 6. TESTING MCP SECURITY SANDBOXING")
    print("=" * 65)
    # Test (a): Non-existent file
    err_missing = json.loads(get_audio_info("c:/non_existent_path_test_123.wav"))
    assert err_missing["status"] == "error"
    print("[PASS] Non-existent file rejected properly.")

    # Test (b): Invalid non-audio file extension
    fake_txt = test_dir / "test_malicious.txt"
    fake_txt.write_text("not audio data")
    err_ext = json.loads(get_audio_info(str(fake_txt)))
    assert err_ext["status"] == "error"
    assert "Unsupported or unsafe file extension" in err_ext["message"]
    print("[PASS] Invalid file extension rejected properly.")

    # Test (c): Protected system directory
    err_sys = json.loads(get_audio_info("C:/Windows/System32/drivers/etc/hosts.wav"))
    assert err_sys["status"] == "error"
    print("[PASS] Restricted system path rejected properly.")

    print("\n" + "=" * 65)
    print(" >>> ALL MCP SERVER TOOLS VERIFIED SUCCESSFULLY! <<< ")
    print("=" * 65)

if __name__ == "__main__":
    run_tests()
