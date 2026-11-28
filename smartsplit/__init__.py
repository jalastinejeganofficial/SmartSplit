"""
SmartSplit MCP - Studio-Grade Music Intelligence & Stem Separation Server.
Model Context Protocol (MCP) tool suite enabling AI agents and LLMs to analyze
audio mixes, detect musical instruments, surgically manipulate sounds, reverse-engineer
arrangements, practice instruments, repair separation artifacts, and execute natural-language remixes.
"""

__version__ = "2.0.0"
__author__ = "SmartSplit Team"

from .analyzer import MusicAnalyzer, AudioAnalysisResult, InstrumentDetail
from .separator import StemSeparator, SeparationResult
from .dsp_math import fast_spectral_separation
from .sound_surgery import SoundSurgeon
from .reverse_engineer import MusicReverseEngineer
from .practice_studio import PracticeStudio, phase_vocoder_time_stretch
from .repair_eval import RepairEvaluator
from .remix_engine import RemixEngine
from .live_stream import LiveStreamAnalyzer

__all__ = [
    "MusicAnalyzer",
    "AudioAnalysisResult",
    "InstrumentDetail",
    "StemSeparator",
    "SeparationResult",
    "fast_spectral_separation",
    "SoundSurgeon",
    "MusicReverseEngineer",
    "PracticeStudio",
    "phase_vocoder_time_stretch",
    "RepairEvaluator",
    "RemixEngine",
    "LiveStreamAnalyzer",
]
