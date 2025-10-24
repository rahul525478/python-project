#!/usr/bin/env python3
"""
Script to train the face emotion detection model
"""

import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from src.face_detection import FaceEmotionDetector
from utils.data_loader import FER2013DataLoader

def main():
    print("Training Face Emotion Detection Model...")

    # Initialize data loader and model
    data_loader = FER2013DataLoader()
    model = FaceEmotionDetector()

    # Load data
    X, y = data_loader.load_data()

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Preprocess for MobileNetV2 (224x224 RGB)
    X_train_processed = np.repeat(X_train, 3, axis=-1)  # Convert grayscale to RGB
    X_train_processed = np.array([np.array(cv2.resize(img, (224, 224))) for img in X_train_processed])

    X_val_processed = np.repeat(X_val, 3, axis=-1)
    X_val_processed = np.array([np.array(cv2.resize(img, (224, 224))) for img in X_val_processed])

    # Train model
    model.train_model((X_train_processed, y_train), (X_val_processed, y_val), epochs=20)

    print("Face model training completed!")

if __name__ == "__main__":
    main()
