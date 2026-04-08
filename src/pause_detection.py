import librosa
import numpy as np

def frames_to_time(frames, sr, hop_length):
    return librosa.frames_to_time(frames, sr=sr, hop_length=hop_length)

def detect_pauses(rms, hop_length, sr, threshold=0.01, min_duration=0.5):
    """
    Detects pauses based on RMS energy dropping below a threshold.
    
    Args:
        rms (np.ndarray): RMS energy array.
        hop_length (int): Hop length used for RMS calculation.
        sr (int): Sample rate.
        threshold (float): Energy threshold below which is considered silence.
        min_duration (float): Minimum duration in seconds to be considered a pause.
        
    Returns:
        list of dict: Each dict contains 'start', 'end', and 'duration' mapped to timestamps.
    """
    # Find active and silent frames
    is_silent = rms < threshold
    
    pauses = []
    in_pause = False
    start_frame = 0
    
    for i, silent in enumerate(is_silent):
        if silent and not in_pause:
            in_pause = True
            start_frame = i
        elif not silent and in_pause:
            in_pause = False
            end_frame = i
            
            start_time = frames_to_time([start_frame], sr=sr, hop_length=hop_length)[0]
            end_time = frames_to_time([end_frame], sr=sr, hop_length=hop_length)[0]
            duration = end_time - start_time
            
            if duration >= min_duration:
                pauses.append({
                    "start": round(float(start_time), 2),
                    "end": round(float(end_time), 2),
                    "duration": round(float(duration), 2)
                })
    
    # Handle pause at the end of the audio
    if in_pause:
        end_frame = len(is_silent) - 1
        start_time = frames_to_time([start_frame], sr=sr, hop_length=hop_length)[0]
        end_time = frames_to_time([end_frame], sr=sr, hop_length=hop_length)[0]
        duration = end_time - start_time
        
        if duration >= min_duration:
            pauses.append({
                "start": round(float(start_time), 2),
                "end": round(float(end_time), 2),
                "duration": round(float(duration), 2)
            })
            
    return pauses
