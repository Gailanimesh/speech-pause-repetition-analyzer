import librosa
import numpy as np
from scipy.spatial.distance import cosine

def frames_to_time(frames, sr, hop_length):
    return librosa.frames_to_time(frames, sr=sr, hop_length=hop_length)

def detect_repetitions(mfcc, hop_length, sr, window_size_sec=0.3, similarity_threshold=0.85):
    """
    Detects repetitions (stuttering) by comparing consecutive MFCC windows.
    
    Args:
        mfcc (np.ndarray): MFCC matrix of shape (n_mfcc, t).
        hop_length (int): Hop length used for MFCC calculation.
        sr (int): Sample rate.
        window_size_sec (float): The length of the syllable/word window to analyze in seconds.
        similarity_threshold (float): Threshold for cosine similarity to identify a repetition.
        
    Returns:
        list of dict: Contains 'start', 'end', 'similarity', and 'duration' for detected repetitions.
    """
    # Calculate how many frames correspond to the given window size
    window_frames = int(librosa.time_to_frames(window_size_sec, sr=sr, hop_length=hop_length))
    
    if window_frames == 0 or mfcc.shape[1] < window_frames * 2:
        # Audio is too short or window too large
        return []
        
    repetitions = []
    
    n_frames = mfcc.shape[1]
    step = max(1, window_frames // 2)  # Overlapping windows
    
    for i in range(0, n_frames - 2 * window_frames, step):
        # Flatten current and next window
        window1 = mfcc[:, i:i+window_frames].flatten()
        window2 = mfcc[:, i+window_frames:i+2*window_frames].flatten()
        
        # Calculate cosine similarity
        if np.linalg.norm(window1) == 0 or np.linalg.norm(window2) == 0:
            continue
            
        sim = 1 - cosine(window1, window2)
        
        if sim >= similarity_threshold:
            start_time = frames_to_time([i], sr=sr, hop_length=hop_length)[0]
            end_time = frames_to_time([i + 2 * window_frames], sr=sr, hop_length=hop_length)[0]
            
            # Simple check: merge closely overlapping identical detections
            if not repetitions or (start_time - repetitions[-1]["end"]) > 0.1:
                repetitions.append({
                    "start": round(float(start_time), 2),
                    "end": round(float(end_time), 2),
                    "duration": round(float(end_time - start_time), 2),
                    "similarity": round(float(sim), 2)
                })
            else:
                # Extend previous detection
                repetitions[-1]["end"] = round(float(end_time), 2)
                repetitions[-1]["duration"] = round(float(end_time - repetitions[-1]["start"]), 2)
                repetitions[-1]["similarity"] = round(float(max(repetitions[-1]["similarity"], sim)), 2)
                
    return repetitions
