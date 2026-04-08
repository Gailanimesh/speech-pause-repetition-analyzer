import librosa
import numpy as np

def extract_rms(y, frame_length=2048, hop_length=512):
    """
    Extracts Root Mean Square (RMS) energy for pause detection.
    
    Args:
        y (np.ndarray): Audio data.
        frame_length (int): Length of the analysis frame.
        hop_length (int): Number of samples between frames.
        
    Returns:
        np.ndarray: 1D array of RMS energy values per frame.
    """
    # librosa.feature.rms returns a 2D array of shape (1, t), we extract the 1D array.
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    return rms

def extract_mfcc(y, sr, n_mfcc=13, n_fft=2048, hop_length=512):
    """
    Extracts Mel-frequency cepstral coefficients (MFCCs) for repetition detection.
    
    Args:
        y (np.ndarray): Audio data.
        sr (int): Sample rate.
        n_mfcc (int): Number of MFCCs to return.
        n_fft (int): Length of the FFT window.
        hop_length (int): Number of samples between frames.
        
    Returns:
        np.ndarray: MFCC matrix of shape (n_mfcc, t).
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    return mfcc
