# SmartSplit MCP 2.0 🎵🤖

> **Model Context Protocol (MCP) Server for Music Intelligence, Sound Surgery, AI Reverse Engineering, Practice Studio, Self-Repair, and Natural Language Audio Remixing.**

🌐 **Live Interactive Studio & Website:** [https://jalastinejeganofficial.github.io/SmartSplit/](https://jalastinejeganofficial.github.io/SmartSplit/)  
📦 **GitHub Repository:** [https://github.com/jalastinejeganofficial/SmartSplit.git](https://github.com/jalastinejeganofficial/SmartSplit.git)

SmartSplit 2.0 transforms AI coding agents and LLMs (Claude Desktop, Cursor, Antigravity, Cline, Roo Code, ChatGPT Desktop) into a **Music Intelligence Studio**:
$$\text{Listen} \;\longrightarrow\; \text{Understand} \;\longrightarrow\; \text{Separate} \;\longrightarrow\; \text{Repair} \;\longrightarrow\; \text{Remix}$$

---

## 🌟 The 10 Flagship Innovations

### 1. 🔬 Innovation 1 — Sound Surgery
- **Select sounds directly from the waveform & spectrogram:** Instead of merely asking for coarse stems, paint or define an exact time-frequency bounding box:
  $$\text{Target} = [t_{\text{start}}, t_{\text{end}}] \times [f_{\text{low}}, f_{\text{high}}]$$
- **"Remove only this sound, keep everything else":** Applies 2D Hann-tapered surgical masks in the STFT domain with phase preservation and zero edge-clicks.
- **Isolate Mode:** Retains only the painted acoustic region while silencing the background.

### 2. 🎼 Innovation 2 — AI Music Reverse Engineer
- **Deconstructs song arrangements:** Analyzes the full audio timeline and generates an arrangement report:
  - `0:00` Ambient intro
  - `0:08` Melodic piano chords enter
  - `0:17` Lead vocal begins (center phantom channel)
  - `0:32` Rhythm section drops (kick + snare transient flux)
  - `1:05` Chorus drops with wide stereo expansion
- **Music Learning & Production Explanations:** Answers questions like *"Why does this chorus sound bigger than the verse?"* by quantifying differentials in RMS loudness (+dB), stereo field expansion (%), high-frequency sparkle, sub-bass weight, and percussive transient density.

### 3. 🎸 Innovation 3 — Instrument Time Machine (Practice Studio)
- **Practice & Learn Any Instrument:** Upload a song, select an instrument (`bass`, `drums`, `guitar`, `vocals`), and pick a section (e.g. Chorus `0:42–0:56`).
- **Phase-Vocoder Time Stretching:** Slows down playback to `0.5x`, `0.75x`, or `0.85x` tempo **without shifting musical pitch**.
- **Generates 4 Practice Tracks:**
  1. `Isolated Solo Stem (1.0x)`
  2. `Minus-One Play-Along Backing Track (1.0x)` (karaoke/practice track)
  3. `Slowed Isolated Stem (e.g. 0.80x)`
  4. `Slowed Backing Track (e.g. 0.80x)`
- **Acoustic Note Tracking:** Detects fundamental pitch sequences (e.g. E2, A2, D3) and provides practice tips.

### 4. 🔍 Innovation 4 — Sound Fingerprint Search
- **Find recurring sounds across a track:** Extracts a normalized 2D spectral embedding from a reference time window and performs cross-correlation across the entire song.
- Identifies recurring vocal hooks, repeated synth riffs, identical drum fills, or sample motifs with timestamps and similarity scores.
- **Batch Removal (`remove_recurring_sound`):** Automatically locates every repeated instance and surgically suppresses it across the whole song.

### 5. 🩹 Innovation 5 — AI Separation Repair & Self-Evaluation
- **Objective Quality Scoring:** Evaluates output stems before export:
  - `residual_bleed_score` (0.0 to 10.0, cross-stem correlation)
  - `preservation_fidelity_score` (0.0 to 10.0, lack of hollow voids)
  - `artifact_risk_level` (`Low`, `Moderate`, `Elevated`)
- **Adaptive Self-Repair:** Automatically applies adaptive Wiener spectral polish and anti-rumble filters to suppress remaining leakage without touching transient punch.

### 6. 🎛️ Innovation 6 — The "What If?" Music Remixer
- **Creative Mix Modifications via DSP:**
  - *"Make the drums 3 dB louder."*
  - *"Lower the bass by 4 dB."*
  - *"Make the instrumental 35% wider in stereo."*
  - *"Dry up vocal reverb."*
  - *"Retime song to 90% speed without pitch change."*
- Recombines stems with master limiter normalization into a pristine remixed audio file.

### 7. ⚡ Innovation 7 — SmartSplit Live Streaming Telemetry
- **Real-Time Audio Chunk Intelligence:** Simulates low-latency streaming audio processing (0.5s–2.0s buffer chunks).
- Tracks instantaneous RMS (dBFS), stereo width, transient activity, and fires real-time triggers:
  - *Vocal Voice Active*
  - *Drop / Heavy Beat Impact*
  - *Dynamic Buildup / Energy Crescendo*

### 8. 🤖 Innovation 8 — Natural Language Audio Workflow Agent
- **Unified Autonomous Audio Agent:** Translates complex natural-language requests into multi-step pipelines:
  > *"I want to practice singing: remove lead vocals, lower drums by 3dB, slow to 80%, and loop the chorus."*
- Automatically chains: Reverse Engineer $\rightarrow$ Slice Chorus $\rightarrow$ Stem Separation $\rightarrow$ Time Stretch $\rightarrow$ Export Practice Bundle.

### 9. 🗺️ Innovation 9 — Separation Confidence Map
- **Transparent Segment-by-Segment Reliability:** Evaluates separation difficulty across time windows:
  - `Intro (0:00–0:15)`: High confidence (low overlap)
  - `Verse (0:15–0:45)`: High confidence (center lead vocal, dry backing)
  - `Chorus (0:45–1:15)`: Moderate/Low confidence (dense polyphonic layering, wide backing vocals, heavy reverb)
- Highlights specific acoustic challenges rather than presenting a false single percentage.

### 10. 🎪 Innovation 10 — Model Playground & AB Comparison
- **Side-by-Side Model Benchmarking:** Benchmarks separation models on a representative slice:
  - **Model A (Fast Stereo DSP):** ~0.2s CPU, instant drafting.
  - **Model B (Transient-Protected DSP):** ~0.3s CPU, high attenuation with protected kick/snare punch.
  - **Model C (Facebook Demucs Neural Network):** Deep learned source separation for polyphonic mixes.
- Delivers a comparative scorecard with synchronized stem outputs.

---

## 🛠️ Architecture: The Intelligence Studio Pipeline

```
                                ┌─────────────────────────────┐
                                │       Audio Input File      │
                                │   (MP3, WAV, FLAC, M4A)     │
                                └──────────────┬──────────────┘
                                               │
                                      [Security Sandbox]
                               (Path, Format & Size Validation)
                                               │
                 ┌─────────────────────────────┼─────────────────────────────┐
                 ▼                             ▼                             ▼
   ┌───────────────────────────┐ ┌───────────────────────────┐ ┌───────────────────────────┐
   │    Music Reverse Eng.     │ │    Stem Separation Engine │ │     Sound Surgery Engine    │
   │  - Arrangement Timeline   │ │  - Fast Transient DSP     │ │  - Time-Freq Bounding Box   │
   │  - Section Classification │ │  - Deep Neural Demucs     │ │  - Fingerprint Search & Rep │
   │  - Why Chorus Sounds Big  │ │  - Unified Normalization  │ │  - 2D Hann Edge Smoothing   │
   │  - Confidence Map         │ │  - AI Self-Repair Polish  │ │  - Recurring Motif Removal  │
   └─────────────┬─────────────┘ └─────────────┬─────────────┘ └─────────────┬─────────────┘
                 │                             │                             │
                 └─────────────────────────────┼─────────────────────────────┘
                                               │
                                               ▼
                                 ┌───────────────────────────┐
                                 │   Practice & Remix Studio │
                                 │  - Phase Vocoder Time     │
                                 │  - Minus-One Backing      │
                                 │  - Parametric 'What If?'  │
                                 │  - Autonomous NLP Agent   │
                                 └───────────────────────────┘
```

---

## 📦 Installation & Setup

### Install via pip
```bash
# Clone the repository
git clone https://github.com/jalastinejeganofficial/SmartSplit.git
cd SmartSplit

# Install in editable mode
pip install -e .
```

### Configure in Cursor (`.cursor/mcp.json`)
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

### Configure in Claude Desktop (`claude_desktop_config.json`)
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

---

## 🚀 Available MCP Tools Reference

| MCP Tool | Innovation | Purpose |
|---|---|---|
| `analyze_music` | Baseline | Acoustic inspection, tempo, dynamic range, frequency balance |
| `detect_instruments` | Baseline | Heuristic presence scores for Vocals, Drums, Bass, Keys, Cymbals |
| `remove_vocals` | Baseline | Fast DSP or Demucs vocal removal and karaoke backing stem |
| `isolate_instrument` | Baseline | Isolate bass, drums, vocals, or accompaniment |
| `separate_stems` | Baseline | 2-stem or 4-stem high-fidelity separation |
| `sound_surgery` | **Inn. 1** | Surgically suppress or isolate sound from time & freq bounds |
| `reverse_engineer_song` | **Inn. 2** | Full arrangement timeline and instrument entrance milestones |
| `explain_mix_contrast` | **Inn. 2** | Explains why section B sounds bigger/louder/wider than section A |
| `practice_instrument_loop` | **Inn. 3** | Practice bundle: solo stem, minus-one backing, and slowed tempo |
| `find_sound_fingerprint` | **Inn. 4** | Spectral cross-correlation to find recurring riffs or sound motifs |
| `remove_recurring_sound` | **Inn. 1 & 4** | Batch-suppresses all recurring sound instances across the song |
| `repair_and_evaluate_stems`| **Inn. 5** | Objective bleed/fidelity scoring + adaptive Wiener self-repair |
| `remix_what_if` | **Inn. 6** | Creative stem gains (dB), stereo widening, de-reverb, and tempo |
| `analyze_live_stream` | **Inn. 7** | Streaming audio chunk telemetry with vocal & drop triggers |
| `natural_language_workflow`| **Inn. 8** | Autonomous end-to-end audio agent executing natural-language goals |
| `get_separation_confidence_map` | **Inn. 9** | Time-varying separation confidence map across all song sections |
| `compare_separation_models`| **Inn. 10** | Model Playground comparative scorecard (Fast DSP vs Demucs) |

---

## 💬 Example Agent Prompts

- **Sound Surgery:**
  > *"Surgically remove the high-pitched beep between 2.1s and 3.4s (3000Hz to 8000Hz) from `track.wav`."*
- **Reverse Engineering:**
  > *"Analyze the arrangement of `song.mp3` and tell me why the chorus sounds bigger than the verse."*
- **Practice Studio:**
  > *"I want to practice the bassline from the chorus of `song.mp3` at 80% speed."*
- **Sound Fingerprint Search:**
  > *"Find where the synth hook at 0:12–0:16 repeats in the rest of `song.mp3` and remove all instances."*
- **The 'What If?' Remixer:**
  > *"Make the drums 2 dB louder, reduce the bass, and widen the instrumental stereo image."*
- **Natural Language Agent:**
  > *"I want to practice singing: remove lead vocals, lower drums by 3dB, slow to 80%, and loop the chorus."*

---

## 🧪 Comprehensive Verification

SmartSplit includes fully self-contained test suites using deterministic synthetic audio generators:

```bash
# Run all 10 Innovations verification suite
python tests/test_innovations_suite.py

# Run all 10 architectural problem verification suite
python tests/test_problems_verification.py

# Run end-to-end MCP tool suite verification
python tests/test_mcp_server.py
```

---

## 📄 License

MIT License. Free for commercial and open-source use.
