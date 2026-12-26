# NeuralTube Hybrid

[![CI](https://github.com/andysaghbini-jpg/Neural-Tube-Hybrid/actions/workflows/ci.yml/badge.svg)](https://github.com/andysaghbini-jpg/Neural-Tube-Hybrid/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)
![JUCE 9](https://img.shields.io/badge/JUCE-9-orange)
![Formats](https://img.shields.io/badge/Formats-AU%20%7C%20VST3%20%7C%20Standalone-informational)
![pluginval](https://img.shields.io/badge/pluginval-Level%2010%20Pass-brightgreen)
![License: AGPLv3](https://img.shields.io/badge/License-AGPLv3-blue.svg)

## About

NeuralTube Hybrid is a tube saturation plugin with a switchable 4×12 guitar cab. It runs as an **AU**, **VST3** or **Standalone** app. It is built in C++20 with **JUCE 9**, **RTNeural (XSIMD)**, **Catch2 v3** and **PyTorch**.

I made this project to bridge music and programming. I learned a lot about model training, SPSC queues and DSP. I also learned how to build a project from scratch. I hope you enjoy.

A small neural network shapes the tone, then a 4×12 cab follows. The audio thread never takes locks or asks for memory. Latency is always 128 samples.

For the look, I used 1970s retro style because I wanted it to feel warm. I added a red Matrix rain to keep the colors consistent. It is meant to feel like old analog gear meeting new tech.

![NeuralTube Hybrid UI](docs/ui.png)

## Quick start

You need CMake, Ninja, Git and a C++20 compiler. See [Prerequisites](#prerequisites).

```bash
git clone --recursive https://github.com/andysaghbini-jpg/Neural-Tube-Hybrid.git
cd Neural-Tube-Hybrid
cmake --preset release
cmake --build --preset release --parallel
```

You should see the built plugins in `build/release/NeuralTubePlugin_artefacts/Release/`.

On macOS, Release builds also install to the folders below. Debug and sanitizer builds do not, so they never replace your DAW plugins.

- `~/Library/Audio/Plug-Ins/Components/NeuralTube Hybrid.component`
- `~/Library/Audio/Plug-Ins/VST3/NeuralTube Hybrid.vst3`

On Linux and Windows, auto-install is off. Copy `build/release/NeuralTubePlugin_artefacts/Release/VST3/NeuralTube Hybrid.vst3` to your DAW's VST3 folder:

- **Linux:** `~/.vst3/`
- **Windows:** `C:\Program Files\Common Files\VST3\` (run the build commands from *x64 Native Tools Command Prompt for VS 2022*)

---

## Key Features

- **Neural tube saturation:** A stereo 16-unit GRU shapes the tone. It reads `[x, drive, env_fast, env_slow]`. It was trained in PyTorch with ESR and multi-resolution STFT loss. RTNeural runs it in C++ with XSIMD.
- **Drive and level:** Drive rises on a curve. The output level is matched for you. A soft limit at `-0.18 dBFS` stops clipping.
- **4×12 cab:** A 40 ms impulse response adds the sound of a 4×12 speaker cab. It uses partitioned FFT convolution at unity gain. It is resampled to match your host. The on/off switch fades over 15 ms.
- **Fixed 128-sample delay:** The dry path and bypass path are delayed to match. They stay in phase. Knob moves are smoothed. Full bypass uses very little CPU.
- **Core without JUCE:** `NeuralTubeDSP` does not need JUCE. You can test, sanitize and time it on its own.
- **Lock-free meters:** The audio thread sends levels and wave shapes to the screen. It does this with no locks and no new memory. The buffers are 128-byte aligned.
- **Retro screen:** The window is `980 × 546` px. It has red digital rain, cached knobs and a 30 Hz scope. It stops drawing when hidden. It works with macOS Reduce Motion.
- **One file to ship:** The weights, cab IR and fonts are built into the plugin.

---

## Architecture & Thread Boundaries

```text
AUDIO THREAD (Real-Time | Zero Allocations | Zero Locks | ScopedNoDenormals)
====================================================================================================
             ┌───► 128-smp Dry Delay Line (PDC-aligned) ───────────────────────────────────┐
             │                                                                             ▼
Input ─► Pre-EQ ─► Drive + GRU-16 (XSIMD) ─► DC Blocker ─► Cab 4×12 ─► Soft Ceiling ─► Dry/Wet ─► Out
                      ▲                                      │ (FFT or                     │
                      │ 15 ms SmoothedValue                  │ 128-smp bypass,             │
                      └─ APVTS Atomics (drive, mix,          │ 15 ms crossfade)            │
                                        cab, active)         ▼                             ▼
                                                           Lock-Free SPSC Queues
                                                     (outputMeterQueue / scopeQueue)
====================================================================================================
UI THREAD (30 Hz Timer | Non-Blocking Drain | Pauses When Hidden)
  • Zero-crossing triggered CRT output scope (+1 / 0 / -1 graticule & live dBFS peak)
  • Pre-baked Retina panel overlay, rain column strips & cached Bakelite rotary dials
  • Live host footer telemetry (Sample Rate, Buffer Size, PDC)
```

## Configuration

All sound settings are controls in the plugin window. Build settings are in `CMakePresets.json`.

| Parameter ID | Display Name | UI Control | Range / Type | Default | Function |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `drive` | Neural Drive | `DRIVE` knob | `0.00` – `1.00` | `0.50` | Exponential tube drive + GRU conditioning with auto-makeup (15 ms smoothed) |
| `mix` | Dry/Wet Mix | `MIX` knob | `0.00` – `1.00` | `1.00` | Phase-aligned dry/wet crossfade (15 ms smoothed) |
| `cab` | Cabinet IR | `CAB 4×12` toggle | Boolean | `On` | Smoothly crossfades (15 ms) between 4×12 FFT convolver and 128-smp bypass delay |
| `active` | Engine Active | `BYPASS` toggle | Boolean | `On` | Smoothly ramps wet mix to `0.0` and switches to dry-only fast path while preserving 128-smp PDC |

---

## Real-Time Performance Benchmarks

I timed a Release build on Apple Silicon. The test ran 20,000 stereo blocks of 128 samples at 48 kHz. Each block has **`2,666.67 µs`** to finish. The cab IR was 1,920 samples long.

| Processing Stage | Mean | p50 | p95 | p99 | Max | % of 2.67 ms Budget (Mean / p99) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Isolated Stereo GRU-16 (H=16, XSIMD)** | 28.34 µs | 27.96 µs | 29.67 µs | 38.33 µs | 70.46 µs | **1.06% / 1.44%** |
| **Full Stereo Hybrid Engine** *(EQ + GRU + FFT Cab + Ceiling)* | **37.39 µs** | **36.75 µs** | **42.42 µs** | **50.75 µs** | **86.83 µs** | **1.40% / 1.90%** |

*Notes:*
- The test asks macOS for a fast core (`QOS_CLASS_USER_INTERACTIVE`). It also warms up for 1,000 blocks. This cuts timing noise.
- `volatile` checksums stop the compiler from removing the audio loops.

---

## Verification & Plugin Validation

### 1. Catch2 v3 Automated Test Suite (7/7 Passing in Debug, Release & ASan/UBSan)

| Test Case | What It Verifies |
| :--- | :--- |
| `C++ RTNeural GRU matches PyTorch golden output within 1e-4` | Sample-for-sample parity between PyTorch and C++ RTNeural on a swept chirp (`maxAbsErr < 1e-4`, `rmsErr < 1e-5`) |
| `Cabinet IR preserves matched midrange volume and engine never overloads 0 dBFS` | Balanced cabinet midrange response (`±4.5 dB` vs cab-off), strictly `< 0 dBFS` output under `+6 dBFS` hot inputs, and exact 128-smp fast-bypass PDC |
| `HybridNeuralEngine performs zero heap allocations across irregular block sizes` | Thread-local `operator new` guard confirms `0` allocations across block sizes `{1, 17, 63, 64, 109, 257, 512}` |
| `HybridNeuralEngine maintains exact 128-sample PDC latency and survives NaN/Inf` | Impulse dry-path latency equals exact `128` samples; `NaN` and `±Inf` inputs remain finite |
| `SPSC queue handles single-threaded capacity and wraparound` | Full/empty boundary and ring-buffer index wraparound invariants |
| `SPSC queue transfers 4.8M audio samples concurrently with zero corruption` | 100 seconds of 48 kHz audio streamed across producer/consumer threads with `0` corrupted samples |
| `TubeStageADAA is numerically stable at silence and extreme overdrive` | ADAA midpoint fallback at `du == 0` and finite output under extreme input (`±100.0`) |

### 2. Host & Format Validation (Release Builds)

- **Apple `auval`:** The AU passed. This covered mono, stereo and rates from 11.025 kHz to 192 kHz. It also covered odd block sizes, the UI, saved settings and automation.
- **Tracktion `pluginval` (level 10):** The VST3 and AU both passed. This covered cold and warm opens, audio with the editor open, thread safety, channel layouts and random settings.

---

## Getting Started

### Prerequisites

- **CMake 3.22+** and **Ninja**
- **C++20 compiler:**
  - **macOS:** Xcode Command Line Tools / Clang
  - **Linux:** GCC 11+ or Clang, plus these packages: `libasound2-dev`, `libjack-jackd2-dev`, `libfreetype-dev`, `libfontconfig1-dev`, `libx11-dev`, `libxcomposite-dev`, `libxcursor-dev`, `libxext-dev`, `libxinerama-dev`, `libxrandr-dev`, `libxrender-dev`, `libxi-dev`, `libglu1-mesa-dev`, `mesa-common-dev`
  - **Windows:** Visual Studio 2022 Build Tools. Use the *x64 Native Tools Command Prompt* with Ninja.
- **Git** (with submodules for `JUCE`, `RTNeural` and `Catch2`)
- *(Optional)* **Python 3.10+** to retrain the model or remake test WAVs
- *(Optional)* **pluginval** to check the VST3 and AU

### Run Unit Tests, Sanitizers & Benchmarks

```bash
# 1. Debug tests (checks for heap allocations)
cmake --preset debug
cmake --build --preset debug --target NeuralTubeTests --parallel
ctest --preset debug --output-on-failure

# 2. Tests with AddressSanitizer + UndefinedBehaviorSanitizer (macOS and Linux only)
cmake --preset sanitizer
cmake --build --preset sanitizer --target NeuralTubeTests --parallel
ctest --preset sanitizer --output-on-failure

# 3. Release tests and speed benchmark
cmake --preset release
cmake --build --preset release --target NeuralTubeTests NeuralTubeBench --parallel
ctest --preset release --output-on-failure
./build/release/NeuralTubeBench        # macOS / Linux
# .\build\release\NeuralTubeBench.exe  # Windows
```

### Validate AU & VST3 Locally

**macOS:**

```bash
# Flush CoreAudio component cache and run Apple auval
killall -9 AudioComponentRegistrar 2>/dev/null || true
auval -v aufx NTub YLab

# Run Tracktion pluginval at Strictness Level 10
PLUGINVAL="/Applications/pluginval.app/Contents/MacOS/pluginval"
"$PLUGINVAL" --strictness-level 10 --validate \
  "build/release/NeuralTubePlugin_artefacts/Release/VST3/NeuralTube Hybrid.vst3"
"$PLUGINVAL" --strictness-level 10 --validate \
  "$HOME/Library/Audio/Plug-Ins/Components/NeuralTube Hybrid.component"
```

**Linux:**

```bash
./pluginval --strictness-level 10 --validate \
  "build/release/NeuralTubePlugin_artefacts/Release/VST3/NeuralTube Hybrid.vst3"
```

**Windows (PowerShell):**

```powershell
.\pluginval.exe --strictness-level 10 --validate `
  "build\release\NeuralTubePlugin_artefacts\Release\VST3\NeuralTube Hybrid.vst3"
```

---

## Examples

Open the standalone app:

```bash
# macOS
open "build/release/NeuralTubePlugin_artefacts/Release/Standalone/NeuralTube Hybrid.app"

# Linux
"./build/release/NeuralTubePlugin_artefacts/Release/Standalone/NeuralTube Hybrid"
```

```powershell
# Windows (PowerShell)
& ".\build\release\NeuralTubePlugin_artefacts\Release\Standalone\NeuralTube Hybrid.exe"
```

Run only the queue tests, after the debug build above:

```bash
ctest --preset debug -R SPSC
```

---

## Troubleshooting

**`external/JUCE` "does not contain a CMakeLists.txt file", or `xsimd/xsimd.hpp` is not found.** Some submodules are missing. Run:

```bash
git submodule update --init --recursive
```

**CMake "was unable to find a build program corresponding to Ninja".** Install Ninja, then try again.

**Linux shows `fatal error: alsa/asoundlib.h: No such file or directory`.** Install the Linux packages listed in [Prerequisites](#prerequisites).

---

## Neural Model Training (Optional)

You do not need Python to build or test. The weights, cab IR and test WAVs are in the repo. To retrain or remake them:

```bash
python3 -m venv training/.venv
source training/.venv/bin/activate            # macOS / Linux
# .\training\.venv\Scripts\Activate.ps1       # Windows (PowerShell)
pip install -r training/requirements.txt

# Train the GRU-16 model and export RTNeural JSON weights
python3 training/train_tube_gru.py

# Regenerate golden input_chirp.wav and expected_output.wav (add --force-ir to rebuild cab IR)
python3 training/generate_golden_test.py
```

---

## Repository Structure

```text
Neural-Tube-Hybrid/
├── .github/
│   └── workflows/ci.yml              # Cross-platform CI (macOS, Linux, Windows): tests, benchmark & pluginval L10
├── CMakeLists.txt                    # NeuralTubeDSP, BinaryData assets, JUCE plugin, tests & benchmark targets
├── CMakePresets.json                 # debug, sanitizer (ASan/UBSan), and release Ninja presets
├── LICENSE                           # GNU Affero General Public License v3.0 (AGPLv3)
├── docs/
│   └── ui.png                        # Retina UI screenshot
├── assets/
│   ├── weights/tube_gru_h16.json     # Exported PyTorch GRU-16 weights (embedded via BinaryData)
│   ├── irs/cab_4x12_48k.wav          # 48 kHz unity-gain 4×12 guitar cabinet IR (1,920 samples)
│   └── fonts/                        # Embedded OFL fonts (Michroma, IBM Plex Mono, Jost, Share Tech Mono)
├── dsp/                              # Header-only, JUCE-free real-time DSP engine
│   ├── TubeStageADAA.h               # 1st-order ADAA waveshaper with midpoint guard & DC blocker
│   ├── LockFreeSPSCQueue.h           # Wait-free 128B cache-aligned SPSC ring buffer & ScopedNoDenormals
│   └── HybridNeuralEngine.h          # Stereo gain-staged GRU-16 + flat FFT convolver + ceiling + 128-smp PDC
├── plugin/                           # JUCE 9 processor, APVTS bindings & custom LookAndFeel UI
│   ├── PluginProcessor.h / .cpp      # Real-time processBlock, IR resampling, 15 ms smoothers & state
│   ├── PluginEditor.h / .cpp         # Cached Retina vintage canvas, rain strips & 30 Hz CRT scope
│   └── VintageLookAndFeel.h          # Embedded OFL typography, cached Bakelite knobs, toggles & slotted screws
├── training/
│   ├── requirements.txt              # Python training dependencies
│   ├── train_tube_gru.py             # PyTorch GRU training with ESR + Multi-Resolution STFT loss
│   └── generate_golden_test.py       # Generates unity-gain 4×12 cab IR & golden WAV fixtures (drive=0.65)
├── tests/
│   ├── golden/                       # Reference input_chirp.wav & expected_output.wav
│   ├── test_spsc_queue.cpp           # Single-threaded wraparound + 4.8M-sample multithreaded stress tests
│   ├── test_python_parity.cpp        # Python-to-C++ RTNeural numerical parity assertion (< 1e-4)
│   └── test_realtime_safety.cpp      # Zero-alloc trap, cab gain/ceiling, 128-smp PDC, NaN/Inf & ADAA tests
├── benchmarks/
│   └── bench_inference.cpp           # Stereo 48 kHz / 128-smp latency benchmark (Mean, p50, p95, p99, Max)
└── external/                         # Git submodules (JUCE 9, RTNeural, Catch2)
```

---

## Typography Credits

All fonts use the SIL Open Font License (OFL). They are built into the plugin.

- **Michroma** — Wordmark (`NEURALTUBE HYBRID`)
- **IBM Plex Mono** (Regular & Bold) — Subtitles, toggles, scope telemetry, footer, and digital rain
- **Jost** (Medium & SemiBold) — Knob titles, sub-labels, and silkscreen scale numerals (`0–10`)
- **Share Tech Mono** — Tabular parameter value readouts

---

## Acknowledgments

- [JUCE](https://juce.com/) — Cross-platform audio plugin framework
- [RTNeural](https://github.com/jatinchowdhury18/RTNeural) — Real-time C++ neural network inference engine
- [Catch2](https://github.com/catchorg/Catch2) — C++ unit testing framework
- [pluginval](https://github.com/Tracktion/pluginval) — Cross-platform audio plugin validation tool

---

## Contributing

Fork the repo and make a branch. Run the [tests](#run-unit-tests-sanitizers--benchmarks) before you open a pull request.

## Roadmap

Ideas and bug reports go in [GitHub issues](https://github.com/andysaghbini-jpg/Neural-Tube-Hybrid/issues).

---

## License

This project uses the [GNU Affero General Public License v3.0 (AGPLv3)](LICENSE). This follows the [JUCE 9 open-source license](https://juce.com/legal/juce-9-licence/). The fonts in `assets/fonts/` use the SIL Open Font License (OFL).