# 🎤 Speech Analysis System (Pause & Repetition Detection)

This is a Python-based audio processing pipeline designed to analyze speech recordings and detect silent segments (pauses) and repetitive speech patterns (stuttering-like behaviors).

It avoids heavy machine learning models, relying entirely on signal processing techniques, specifically:
- **RMS Energy:** To detect silence.
- **MFCC (Mel-frequency cepstral coefficients) with Cosine Similarity:** To detect repeating vocal characteristics over adjacent windows.

---

## 🛠️ Setup Instructions

### 1. Requirements

Ensure you are using Python 3.8+. Install required dependencies:

```bash
pip install -r requirements.txt
```

### 2. File Overview

*   `main.py` - Core entry point handling CLI logic.
*   `src/preprocess.py` - Loads audio, normalizes amplitude, and applies an optional highpass filter to reduce low-frequency noise.
*   `src/features.py` - Extracts RMS and MFCC feature arrays using `librosa`.
*   `src/pause_detection.py` - Evaluates RMS energy against thresholds to map out pauses.
*   `src/repetition_detection.py` - Slides a duration window over MFCCs and computes cosine similarity to detect repetitions.
*   `src/utils.py` - Utilities for JSON/text output formatting and `matplotlib` plotting.
*   `generate_test_audio.py` - Utility to synthesize a test audio file to verify the pipeline.

---

## 🚀 Usage

Use the CLI to run the analysis on any `.wav` file:

```bash
python main.py --input test_audio.wav
```

### Advanced Usage Flags:

| Flag | Description | Default |
|---|---|---|
| `--input` | **(Required)** Path to input `.wav` | None |
| `--threshold-pause` | RMS energy threshold below which frames are considered silent | `0.015` |
| `--min-pause-duration` | Minimum length of silence in seconds to be mapped as a pause | `0.4` |
| `--threshold-rep` | Cosine similarity threshold (0 to 1) for a repeating syllable | `0.85` |
| `--json` | Outputs the result arrays in JSON format | Text output |
| `--plot` | Saves a waveform and RMS plot as `speech_analysis_plot.png` | `False` |

---

## 📊 Example Visualization

Run:
```bash
python generate_test_audio.py
python main.py --input test_audio.wav --plot
```

You will receive an output similar to:
```
Speech Analysis Report
======================

Pause Segments:
[0.46s - 0.98s] (Duration: 0.51s)
[1.76s - 2.28s] (Duration: 0.51s)

Total Pause Duration: 1.02s

Repetitions Detected:
1. [Time: 0.00s - 2.65s] Similarity: 0.98
```
A visual plot showing waveform, energy, and labeled segments will be saved in the directory!

---

## 🎵 Custom Audio Testing (AAC format)

If you have custom audio files in non-wav formats like `tesingaudio.aac`, `librosa` might fail without system-level FFmpeg installed. You can easily convert them using pure Python via `PyAV`!

1. Install PyAV:
   ```bash
   pip install av
   ```
2. Convert and test:
   ```bash
   # Run your provided conversion script
   python convert.py 
   
   # Run the analysis on the generated wav file
   python main.py --input testingaudio.wav --plot
   ```
