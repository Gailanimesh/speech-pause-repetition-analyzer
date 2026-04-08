import argparse
import logging
import sys
import os

from src.preprocess import load_audio, normalize_audio, reduce_noise
from src.features import extract_rms, extract_mfcc
from src.pause_detection import detect_pauses
from src.repetition_detection import detect_repetitions
from src.utils import format_output, plot_analysis

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Speech Analysis System for Pause and Repetition Detection")
    parser.add_argument("--input", type=str, required=True, help="Path to the input audio file (.wav)")
    parser.add_argument("--threshold-pause", type=float, default=0.015, help="RMS energy threshold for pause detection")
    parser.add_argument("--threshold-rep", type=float, default=0.85, help="Cosine similarity threshold for repetition detection")
    parser.add_argument("--min-pause-duration", type=float, default=0.4, help="Minimum duration for a pause (seconds)")
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")
    parser.add_argument("--plot", action="store_true", help="Generate and save an analysis plot")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        logging.error(f"Input file not found: {args.input}")
        sys.exit(1)
        
    logging.info(f"Analyzing {args.input}...")
    
    # 1. Preprocessing
    try:
        y, sr = load_audio(args.input)
    except Exception as e:
        logging.error(f"Failed to load audio: {e}")
        sys.exit(1)
        
    y = normalize_audio(y)
    y = reduce_noise(y, sr)
    
    # Parameters for analysis
    hop_length = 512
    frame_length = 2048
    
    # 2. Feature Extraction
    logging.info("Extracting features...")
    rms = extract_rms(y, frame_length=frame_length, hop_length=hop_length)
    mfcc = extract_mfcc(y, sr, hop_length=hop_length, n_fft=frame_length)
    
    # 3. Pause Detection
    logging.info("Detecting pauses...")
    pauses = detect_pauses(rms, hop_length, sr, threshold=args.threshold_pause, min_duration=args.min_pause_duration)
    
    # 4. Repetition Detection
    logging.info("Detecting repetitions...")
    repetitions = detect_repetitions(mfcc, hop_length, sr, similarity_threshold=args.threshold_rep)
    
    # 5. Output
    output_str = format_output(args.input, pauses, repetitions, output_json=args.json)
    
    if args.json:
        print(output_str)
    else:
        print("\n" + output_str)
        
    # Optional Plotting
    if args.plot:
        plot_path = "speech_analysis_plot.png"
        logging.info("Generating plot...")
        plot_analysis(y, sr, rms, hop_length, pauses, repetitions, output_path=plot_path)

if __name__ == "__main__":
    main()
