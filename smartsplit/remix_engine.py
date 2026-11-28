"""
The "What If?" Music Remixer & Natural Language Audio Workflow Agent.
Innovation 6 & Innovation 8:
  - Natural-language music modifier translating creative prompts into DSP stem processing chains.
  - Controls stem balances (drums +3dB, softer bass), stereo width, de-reverberation, and tempo retiming.
  - Autonomous audio workflow agent orchestrating multi-step audio pipelines (Reverse Engineer -> Separate -> Repair -> Practice Loop -> Remix).
"""

import re
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np

from .audio_utils import load_audio, save_audio, format_duration
from .security import validate_audio_path, validate_output_directory
from .separator import StemSeparator
from .practice_studio import phase_vocoder_time_stretch, PracticeStudio
from .reverse_engineer import MusicReverseEngineer
from .config import DEFAULT_OUTPUT_DIR


class RemixEngine:
    """Creative stem remixer and autonomous NLP workflow orchestrator."""

    def __init__(self, default_output_dir: Optional[Path] = None):
        self.output_dir = Path(default_output_dir) if default_output_dir else DEFAULT_OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.separator = StemSeparator(default_output_dir=self.output_dir)
        self.reverse_engineer = MusicReverseEngineer()
        self.practice_studio = PracticeStudio(default_output_dir=self.output_dir)

    def remix_what_if(
        self,
        audio_path: str | Path,
        drums_gain_db: float = 0.0,
        bass_gain_db: float = 0.0,
        vocals_gain_db: float = 0.0,
        other_gain_db: float = 0.0,
        instrumental_stereo_width: float = 1.0, # 1.0 = normal, >1.0 = wider, 0.0 = mono
        vocal_de_reverb: bool = False,
        tempo_speed_ratio: float = 1.0,
        quality: str = "fast",
        output_dir: Optional[str | Path] = None
    ) -> Dict[str, Any]:
        """
        Innovation 6 — The "What If?" Music Engine:
        Modifies mix balances and acoustic staging by separating stems,
        applying parametric DSP modifiers, and reconstructing the final master remix.
        """
        source = validate_audio_path(audio_path)
        target_dir = validate_output_directory(output_dir, self.output_dir / "what_if_remix")

        # 1. Separate into 4 stems
        sep_res = self.separator.separate_stems(
            source,
            stems=4,
            quality=quality,
            output_dir=target_dir / "temp_stems"
        )
        stems = sep_res["stems"]

        voc_data, sr = load_audio(Path(stems["vocals"]))
        drums_data, _ = load_audio(Path(stems["drums"]))
        bass_data, _ = load_audio(Path(stems["bass"]))
        other_data, _ = load_audio(Path(stems["other"]))

        min_len = min(len(voc_data), len(drums_data), len(bass_data), len(other_data))
        voc_data = voc_data[:min_len]
        drums_data = drums_data[:min_len]
        bass_data = bass_data[:min_len]
        other_data = other_data[:min_len]

        applied_actions = []

        # 2. Apply stem gains
        def apply_gain(data, gain_db):
            if abs(gain_db) < 0.1:
                return data
            if gain_db <= -60.0:
                return np.zeros_like(data)
            lin = 10.0 ** (gain_db / 20.0)
            return data * lin

        if abs(drums_gain_db) >= 0.1:
            drums_data = apply_gain(drums_data, drums_gain_db)
            applied_actions.append(f"Drums adjusted by {drums_gain_db:+.1f} dB")

        if abs(bass_gain_db) >= 0.1:
            bass_data = apply_gain(bass_data, bass_gain_db)
            applied_actions.append(f"Bass adjusted by {bass_gain_db:+.1f} dB")

        if abs(vocals_gain_db) >= 0.1:
            voc_data = apply_gain(voc_data, vocals_gain_db)
            applied_actions.append(f"Vocals adjusted by {vocals_gain_db:+.1f} dB")

        if abs(other_gain_db) >= 0.1:
            other_data = apply_gain(other_data, other_gain_db)
            applied_actions.append(f"Melodic accompaniment adjusted by {other_gain_db:+.1f} dB")

        # 3. Stereo width adjustment on accompaniment & other
        if abs(instrumental_stereo_width - 1.0) > 0.05:
            for stem_arr in [other_data, drums_data]:
                if stem_arr.ndim == 2:
                    mid = (stem_arr[:, 0] + stem_arr[:, 1]) * 0.5
                    side = (stem_arr[:, 0] - stem_arr[:, 1]) * 0.5
                    # Scale side channel to expand or narrow stereo image
                    side *= instrumental_stereo_width
                    stem_arr[:, 0] = mid + side
                    stem_arr[:, 1] = mid - side
            applied_actions.append(f"Instrumental stereo width scaled to {instrumental_stereo_width * 100:.0f}%")

        # 4. Vocal de-reverberation (attenuate diffuse side reverb)
        if vocal_de_reverb and voc_data.ndim == 2:
            mid = (voc_data[:, 0] + voc_data[:, 1]) * 0.5
            side = (voc_data[:, 0] - voc_data[:, 1]) * 0.5
            # Attenuate side channel by 70% to dry up vocal reverb
            side *= 0.30
            voc_data[:, 0] = mid + side
            voc_data[:, 1] = mid - side
            applied_actions.append("Active vocal de-reverberation applied (diffuse stereo reverb dried)")

        # 5. Recombine stems into master mix
        remix = voc_data + drums_data + bass_data + other_data

        # 6. Time stretching if requested
        if abs(tempo_speed_ratio - 1.0) > 0.02:
            remix = phase_vocoder_time_stretch(remix, speed_ratio=tempo_speed_ratio, sr=sr)
            applied_actions.append(f"Audio tempo retimed to {int(tempo_speed_ratio * 100)}% without pitch shift")

        # Master limiter / headroom normalization
        max_peak = np.max(np.abs(remix))
        if max_peak > 0.95:
            remix = remix * (0.92 / max_peak)

        out_path = target_dir / f"{source.stem}_what_if_remix.wav"
        save_audio(out_path, remix, sr)

        return {
            "status": "success",
            "operation": "what_if_remix",
            "source_file": source.name,
            "output_path": str(out_path),
            "actions_applied": applied_actions or ["Stem re-balancing and master normalization"],
            "parameters": {
                "drums_gain_db": drums_gain_db,
                "bass_gain_db": bass_gain_db,
                "vocals_gain_db": vocals_gain_db,
                "other_gain_db": other_gain_db,
                "instrumental_stereo_width": instrumental_stereo_width,
                "vocal_de_reverb": vocal_de_reverb,
                "tempo_speed_ratio": tempo_speed_ratio
            },
            "summary": (
                f"Generated 'What If?' remix for '{source.name}'. Applied: {'; '.join(applied_actions)}. "
                f"Saved to {out_path.name}."
            )
        }

    def execute_natural_language_workflow(
        self,
        audio_path: str | Path,
        instruction_prompt: str,
        output_dir: Optional[str | Path] = None
    ) -> Dict[str, Any]:
        """
        Innovation 8 — Natural Language to Audio Workflow Agent:
        Parses high-level user instructions and translates them into an autonomous multi-step pipeline.
        Example: "I want to practice singing: remove lead vocals, lower drums by 3dB, slow to 80%, and loop the chorus."
        """
        source = validate_audio_path(audio_path)
        prompt_lower = instruction_prompt.lower()
        pipeline_log = []

        # 1. Check if user wants a practice loop or section extraction
        is_practice = any(w in prompt_lower for w in ["practice", "rehearse", "loop", "learn"])
        target_section = "chorus" if "chorus" in prompt_lower else ("verse" if "verse" in prompt_lower else None)

        # Parse speed ratio (e.g. "80%", "0.75x", "slow to 85%")
        speed = 1.0
        speed_match = re.search(r'(\d{2,3})\s*%', prompt_lower)
        if speed_match:
            speed = float(speed_match.group(1)) / 100.0
        else:
            speed_x = re.search(r'(0\.\d{1,2})\s*x', prompt_lower)
            if speed_x:
                speed = float(speed_x.group(1))

        # Check vocal adjustments
        remove_vocals = any(w in prompt_lower for w in ["remove vocal", "remove lead", "karaoke", "no vocal", "instrumental"])
        voc_gain = -90.0 if remove_vocals else 0.0

        # Check drum adjustments
        drum_gain = 0.0
        if "lower drum" in prompt_lower or "quieter drum" in prompt_lower or "softer drum" in prompt_lower:
            db_match = re.search(r'(\d+)\s*db', prompt_lower)
            drum_gain = -float(db_match.group(1)) if db_match else -3.5
        elif "louder drum" in prompt_lower or "boost drum" in prompt_lower:
            db_match = re.search(r'(\d+)\s*db', prompt_lower)
            drum_gain = float(db_match.group(1)) if db_match else 3.0

        # Check bass adjustments
        bass_gain = 0.0
        if "lower bass" in prompt_lower or "softer bass" in prompt_lower:
            bass_gain = -4.0
        elif "boost bass" in prompt_lower or "heavier bass" in prompt_lower:
            bass_gain = 3.5

        # Check width adjustments
        width = 1.35 if any(w in prompt_lower for w in ["wider", "spacious", "widen"]) else 1.0
        de_reverb = any(w in prompt_lower for w in ["dry", "de-reverb", "remove reverb"])

        pipeline_log.append("Interpreted natural language goals and mapped parameters")

        # If it's a practice loop request with section loop:
        if is_practice and target_section:
            pipeline_log.append(f"Detected practice workflow targeting {target_section.capitalize()} section")
            inst_target = "vocals" if "sing" in prompt_lower else ("bass" if "bass" in prompt_lower else "drums")
            res_practice = self.practice_studio.create_practice_session(
                source,
                target_instrument=inst_target,
                section=target_section,
                speed_ratio=speed if speed != 1.0 else 0.85,
                output_dir=output_dir
            )
            return {
                "status": "success",
                "workflow_type": "practice_learning_pipeline",
                "instruction": instruction_prompt,
                "pipeline_steps_executed": [
                    "Reverse-engineered song structure to locate section timestamps",
                    f"Extracted {target_section.capitalize()} loop",
                    f"Generated minus-one practice backing track ({inst_target} removed)",
                    f"Applied pitch-preserving time stretch ({int(speed * 100 if speed != 1.0 else 85)}% tempo)",
                    "Extracted musical notes and guidance"
                ],
                "result": res_practice,
                "summary": f"Autonomous practice workflow completed: {res_practice['summary']}"
            }

        # Otherwise execute remix pipeline
        pipeline_log.append("Executing multi-stem DSP remix pipeline")
        remix_res = self.remix_what_if(
            source,
            drums_gain_db=drum_gain,
            bass_gain_db=bass_gain,
            vocals_gain_db=voc_gain,
            instrumental_stereo_width=width,
            vocal_de_reverb=de_reverb,
            tempo_speed_ratio=speed,
            output_dir=output_dir
        )

        return {
            "status": "success",
            "workflow_type": "creative_remix_pipeline",
            "instruction": instruction_prompt,
            "pipeline_steps_executed": [
                "Parsed creative natural language intent",
                "4-stem high-fidelity source separation",
                "Parametric gain, spatial width, and de-reverberation matrix",
                f"Time-stretch retiming ({int(speed * 100)}% tempo)" if speed != 1.0 else "Original tempo maintained",
                "Master reconstruction and limiter export"
            ],
            "result_file": remix_res["output_path"],
            "details": remix_res,
            "summary": f"Completed NLP audio workflow: {remix_res['summary']}"
        }
