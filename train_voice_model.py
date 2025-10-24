#!/usr/bin/env python3
"""
Script to train the voice emotion detection model
"""

import os
from src.voice_detection import VoiceEmotionDetector
from utils.data_loader import RAVDESSDataLoader

def main():
    print("Training Voice Emotion Detection Model...")

    # Initialize data loader and model
    data_loader = RAVDESSDataLoader()
    model = VoiceEmotionDetector()

    # Load data
    X, y = data_loader.load_data()

    # Train model
    model.train_model('data/RAVDESS', epochs=50)

    print("Voice model training completed!")

if __name__ == "__main__":
    main()
