# SmartSplit MCP 🎵🤖

> **Model Context Protocol (MCP) Server for Acoustic Music Analysis, Heuristic Instrument Detection, and High-Fidelity Vocal & Stem Separation.**

🌐 **Live Interactive Website & Multi-Stem Studio:** [https://jalastinejeganofficial.github.io/SmartSplit/](https://jalastinejeganofficial.github.io/SmartSplit/)  
📦 **GitHub Repository:** [https://github.com/jalastinejeganofficial/SmartSplit.git](https://github.com/jalastinejeganofficial/SmartSplit.git)

SmartSplit MCP brings acoustic music inspection and source separation capabilities directly to any LLM or AI agent (Claude Desktop, Cursor, Antigravity, Cline, Roo Code, ChatGPT Desktop).

With SmartSplit, an AI agent can listen to any song (MP3, WAV, FLAC, M4A, OGG), inspect its acoustic staging, analyze what instruments are present in the mix using spectral heuristics, assess vocal separation difficulty, and isolate or remove vocals and instruments using stereo-aware DSP and deep learning (Facebook Demucs).

---

## ⚡ Key Capabilities

1. **Acoustic Music Analysis (`analyze_music`)**:
   - In-depth acoustic inspection of any audio track.
   - Computes stereo width, phantom center localization, RMS, dynamic range, and estimated tempo (BPM).
   - Frequency band decomposition: Sub-Bass, Bass, Low-Mid, High-Mid, Treble, and Air.
   - Calculates a **Vocal Separation Difficulty Tier** (`Easy`, `Moderate`, `Challenging`) with confidence assessment and estimated attenuation range.

2. **Acoustic Instrument Detection (`detect_instruments`)**:
   - Detects active instruments in the mix using calibrated spectral heuristics:
     - 🎤 **Vocals** (Lead & Backing formants, phantom center localization)
     - 🥁 **Drums & Percussion** (Kick, snare transients, rhythmic pulse)
     - 🎸 **Bass** (Low-end fundamental energy, 30-250 Hz)
     - 🎹 **Guitars / Keyboards / Synths** (Mid-range harmonic chords & stereo spread)
     - 🪙 **Cymbals & Shimmer Air** (High-frequency sparkle > 8kHz)
   - Every instrument report includes `heuristic_score`, mix placement, frequency band, and acoustic caveats regarding polyphonic frequency overlap.

3. **Stereo-Aware Vocal Removal (`remove_vocals`)**:
   - Extracts an **Instrumental Backing Track** and isolated **Vocals Stem**.
   - **Stereo DSP Mode (`quality='fast'`)**:
     - **Stereo-Aware Center-Channel Panning Cancellation**: Identifies in-phase, equal-amplitude components (100 Hz to 12 kHz).
     - **Percussive Transient Protection**: Detects percussive attack onsets (spectral flux) and relaxes center suppression, preserving centered kick drum punch and snare snap from being hollowed out.
     - **Stereo Side De-Reverberation**: Mutes stereo vocal reverb reflections in the side channel $(L - R)$.
     - **Sub-Bass Preservation**: Preserves low-frequency rhythm fundamentals (< 100 Hz).
     - **Linear Reconstruction Property**: Strictly maintains sample-accurate linear reconstruction with shared master scaling:
       $$\text{Original}(t) \cdot \text{scale} = \text{Instrumental}(t) + \text{Vocal}(t)$$
     - Executes in **< 2 seconds** on CPU with zero model downloads.
   - **Deep Neural Mode (`quality='demucs'`)**:
     - Facebook Demucs (`htdemucs`) deep neural network trained on MUSDB18-HQ for complex polyphonic separation.

4. **Targeted Instrument Isolation (`isolate_instrument`)**:
   - Isolate specific musical elements on demand:
     - `vocals`: Isolated lead vocal stem.
     - `instrumental`: Backing track without center vocals.
     - `bass`: Low-frequency fundamental band (<200 Hz via DSP) or Demucs neural bass stem.
     - `drums`: HPSS percussive transient extraction (DSP) or Demucs drum stem.
     - `other`: Stereo melodic harmony (keys, guitars, synths).

5. **Multi-Stem Separation (`separate_stems`)**:
   - Supports 2-stem (`vocals`, `instrumental`) and 4-stem (`vocals`, `drums`, `bass`, `other`) separation.
   - Fast mode provides instant 4-way spectral decomposition; high mode runs Demucs 4-source neural separation.

---

## 🛡️ Enterprise Security & Sandboxing

SmartSplit MCP is engineered with strict security boundaries to prevent path traversal, resource exhaustion, and unauthorized file access:
- **Path Canonicalization & Traversal Prevention**: Resolves symlinks and canonicalizes paths with `Path.resolve()`; rejects directory traversal (`..`).
- **Directory Sandboxing**: Optional `SMARTSPLIT_ALLOWED_DIRS` environment variable to restrict audio access to specific folders.
- **Restricted System Roots**: Explicitly blocks access to sensitive system directories (e.g. `C:\Windows`, `/etc`, `/sys`, `/proc`).
- **File Extension Whitelist**: Only processes validated audio formats: `.mp3`, `.wav`, `.flac`, `.ogg`, `.m4a`, `.aac`, `.aiff`, `.wma`.
- **Resource Limits**: Enforces a maximum file size cap (default: 250 MB) and maximum duration limit (default: 30 minutes) to avoid host resource starvation.

---

## 🛠️ Architecture & Acoustic Design

```
                          ┌─────────────────────────────┐
                          │       Audio Input File      │
                          │   (MP3, WAV, FLAC, M4A)     │
                          └──────────────┬──────────────┘
                                         │
                                [Security Sandbox]
                         (Path, Size, Format Validation)
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
   ┌───────────────────────────┐                   ┌───────────────────────────┐
   │    MusicAnalyzer Engine   │                   │    StemSeparator Engine   │
   │  - FFT Frequency Spectrum │                   │  - Fast Stereo-Aware DSP  │
   │  - Mid/Side Energy Ratio  │                   │    - Center Cancellation  │
   │  - Transient Flux & BPM   │                   │    - Transient Protection │
   │  - Heuristic Scoring      │                   │    - Unified Normalization│
   │  - Difficulty Tiers       │                   │  - Deep Neural Demucs     │
   └─────────────┬─────────────┘                   └─────────────┬─────────────┘
                 │                                               │
                 ▼                                               ▼
       Acoustic Report &                               Separated Audio Stems
     Heuristic Instrument Scores                      (Vocals, Inst, Drums, Bass)
```

---

## 📦 Installation

### Prerequisites
- Python 3.10 or higher
- FFmpeg (recommended for decoding proprietary audio codecs)

### Install via pip
```bash
# Clone the repository
git clone https://github.com/jalastinejeganofficial/SmartSplit.git
cd SmartSplit

# Install in editable mode
pip install -e .
```

Or install dependencies directly:
```bash
pip install -r requirements.txt
```

---

## 🔌 Connecting SmartSplit to AI Agents

### 1. Cursor (`.cursor/mcp.json`)
```json
{
  "mcpServers": {
    "smartsplit": {
      "command": "python",
      "args": ["-m", "smartsplit.server"],
      "env": {
        "PYTHONPATH": "c:/SmartSplit"
      }
    }
  }
}
```

### 2. Claude Desktop
Add this to your `claude_desktop_config.json`:
- **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`
- **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "smartsplit": {
      "command": "python",
      "args": ["-m", "smartsplit.server"],
      "env": {
        "PYTHONPATH": "c:\\SmartSplit"
      }
    }
  }
}
```

### 3. Antigravity IDE / Antigravity CLI
Add to `mcp_servers.json`:
```json
{
  "smartsplit": {
    "command": "python",
    "args": ["-m", "smartsplit.server"],
    "env": {
      "PYTHONPATH": "c:/SmartSplit"
    }
  }
}
```

---

## 🚀 Available MCP Tools & Parameters

### 1. `analyze_music`
Performs acoustic inspection and reverse-engineers the audio mix using spectral heuristics.
- **Parameters**:
  - `audio_path` (string, required): Path to the audio file.
  - `sample_limit_seconds` (number, optional, default: 60.0): Duration of audio to inspect.

### 2. `detect_instruments`
Instrument presence detector using acoustic heuristics.
- **Parameters**:
  - `audio_path` (string, required): Path to the audio file.

### 3. `remove_vocals`
Separates lead vocals and instrumental backing track.
- **Parameters**:
  - `audio_path` (string, required): Source audio file path.
  - `quality` (string, optional, default: `"fast"`): `"fast"` (stereo DSP) or `"demucs"` / `"high"` (neural model).
  - `high_attenuation` (boolean, optional, default: `True`): Side-channel de-reverberation.
  - `output_dir` (string, optional): Directory to save separated WAV stems.

### 4. `isolate_instrument`
Isolates a single requested instrument from the mix.
- **Parameters**:
  - `audio_path` (string, required): Path to the audio file.
  - `instrument` (string, optional, default: `"vocals"`): `"vocals"`, `"instrumental"`, `"drums"`, `"bass"`, or `"other"`.
  - `quality` (string, optional, default: `"fast"`): `"fast"` (DSP) or `"high"` (Demucs).
  - `output_dir` (string, optional).

### 5. `separate_stems`
Splits audio into 2 or 4 stems.
- **Parameters**:
  - `audio_path` (string, required): Source audio file path.
  - `stems` (integer, optional, default: `2`): `2` (vocals + instrumental) or `4` (vocals + drums + bass + other).
  - `quality` (string, optional, default: `"fast"`).
  - `output_dir` (string, optional).

### 6. `get_audio_info`
Instant metadata check (duration, sample rate, peak dBFS, RMS dBFS, dynamic range).
- **Parameters**:
  - `audio_path` (string, required): Path to the audio file.

---

## 🧪 Verification & Testing

SmartSplit includes a self-contained synthetic test suite that requires zero external music files:

```bash
# Run comprehensive verification of all 10 problem fixes
python tests/test_problems_verification.py

# Run individual component suites
python tests/test_analyzer.py
python tests/test_separator.py
python tests/test_mcp_server.py
```

---

## 📄 License

MIT License. Free for commercial and personal open-source use.
