import json
import matplotlib.pyplot as plt
import librosa
import numpy as np
import os

def format_output(pauses, repetitions, output_json=False):
    """
    Formats the analysis output as text or JSON.
    """
    total_pause_duration = sum([p["duration"] for p in pauses])
    
    data = {
        "pauses": [ [p["start"], p["end"]] for p in pauses ],
        "total_pause_duration": round(total_pause_duration, 2),
        "repetitions": [
            {
                "pattern_start": r["start"],
                "pattern_end": r["end"],
                "similarity": r["similarity"]
            } for r in repetitions
        ]
    }
    
    if output_json:
        return json.dumps(data, indent=2)
        
    # Text format
    output = "Speech Analysis Report\n======================\n\n"
    
    output += "Pause Segments:\n"
    if pauses:
        for p in pauses:
            output += f"[{p['start']:.2f}s - {p['end']:.2f}s] (Duration: {p['duration']:.2f}s)\n"
    else:
        output += "No pauses detected.\n"
        
    output += f"\nTotal Pause Duration: {total_pause_duration:.2f}s\n\n"
    
    output += "Repetitions Detected:\n"
    if repetitions:
        for i, r in enumerate(repetitions):
            output += f"{i+1}. [Time: {r['start']:.2f}s - {r['end']:.2f}s] Similarity: {r['similarity']:.2f}\n"
    else:
        output += "No repetitions detected.\n"
        
    return output

def plot_analysis(y, sr, rms, hop_length, pauses, repetitions, output_path="analysis_plot.png"):
    """
    Generates and saves a plot showing the audio waveform and RMS energy with detected pauses.
    """
    # Calculate time bins directly
    times_rms = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    times_waveform = np.linspace(0, len(y) / sr, num=len(y))
    
    plt.figure(figsize=(12, 6))
    
    # Plot normalized waveform
    plt.plot(times_waveform, y, label="Audio Waveform", alpha=0.4, color='gray')
    
    # Plot RMS Energy
    plt.plot(times_rms, rms, label="RMS Energy", color='blue')
    
    # Highlight pauses
    for i, p in enumerate(pauses):
        plt.axvspan(p["start"], p["end"], color='red', alpha=0.3, label="Pause" if i == 0 else "")
        
    # Highlight repetitions
    for i, r in enumerate(repetitions):
        plt.axvspan(r["start"], r["end"], color='orange', alpha=0.5, label="Repetition (Stutter)" if i == 0 else "")
        
    plt.title("Speech Analysis: Pauses and Repetitions")
    plt.xlabel("Time (s)")
    plt.ylabel("Normalized Amplitude / Energy")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Plot saved successfully to {os.path.abspath(output_path)}")
