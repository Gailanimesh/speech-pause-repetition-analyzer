import numpy as np
from scipy.io import wavfile
import os

def generate_test_audio(filename='test_audio.wav', sr=22050):
    # Lengths
    t_1hz = np.linspace(0, 0.4, int(0.4 * sr)) # 0.4 seconds speech simulation
    t_short = np.linspace(0, 0.3, int(0.3 * sr)) # 0.3 seconds short syllable
    silence = np.zeros(int(0.6 * sr)) # 0.6 seconds pause
    short_silence = np.zeros(int(0.1 * sr)) # 0.1 second pause
    
    # Frequencies to somewhat mimic syllables with different pitches
    syl1 = np.sin(2 * np.pi * 300 * t_1hz) * 0.8
    syl2 = np.sin(2 * np.pi * 500 * t_short) * 0.8  # Stutter syllable
    syl3 = np.sin(2 * np.pi * 400 * t_1hz) * 0.8

    # Sequence: Syllable 1 -> Long Pause -> Syllable 2 -> Short Pause -> Syllable 2 (Repetition) -> Long Pause -> Syllable 3
    audio = np.concatenate([
        syl1, 
        silence, 
        syl2, short_silence, syl2, 
        silence, 
        syl3
    ])
    
    wavfile.write(filename, sr, audio.astype(np.float32))
    print(f"Generated {filename}")

if __name__ == "__main__":
    generate_test_audio()
