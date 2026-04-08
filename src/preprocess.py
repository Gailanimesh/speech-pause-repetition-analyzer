import librosa
import numpy as np
from scipy.signal import butter, lfilter

def load_audio(file_path, target_sr=22050):
    """
    Loads audio file, converts to mono, and resamples.
    
    Args:
        file_path (str): Path to the audio file.
        target_sr (int): Target sampling rate.
        
    Returns:
        tuple: (audio_data, sample_rate)
    """
    # librosa automatically converts to mono and resampling to target_sr
    y, sr = librosa.load(file_path, sr=target_sr, mono=True)
    return y, sr

def normalize_audio(y):
    """
    Normalizes audio amplitude to the range [-1.0, 1.0].
    
    Args:
        y (np.ndarray): Audio data.
        
    Returns:
        np.ndarray: Normalized audio data.
    """
    max_val = np.abs(y).max()
    if max_val > 0:
        return y / max_val
    return y

def butter_highpass(cutoff, fs, order=5):
    """Helper function to create a highpass filter."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    return b, a

def reduce_noise(y, sr, cutoff=80.0):
    """
    Applies a simple high-pass filter to reduce low-frequency noise (e.g., rumble, mic bumps).
    
    Args:
        y (np.ndarray): Audio data.
        sr (int): Sample rate.
        cutoff (float): Cutoff frequency in Hz.
        
    Returns:
        np.ndarray: Filtered audio data.
    """
    b, a = butter_highpass(cutoff, sr, order=5)
    y_filtered = lfilter(b, a, y)
    return y_filtered
