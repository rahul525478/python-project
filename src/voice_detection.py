import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

class VoiceEmotionDetector:
    def __init__(self):
        self.emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
        self.model = self._build_model()
        self.model_path = 'models/voice_emotion_model.h5'

        # Load or train model
        if os.path.exists(self.model_path):
            self.model.load_weights(self.model_path)
        else:
            print("Warning: Pre-trained voice model not found. Using untrained model.")

    def _build_model(self):
        class CNNLSTMModel(nn.Module):
            def __init__(self, num_classes=8):
                super(CNNLSTMModel, self).__init__()
                self.conv1 = nn.Conv1d(1, 64, kernel_size=3, padding=1)
                self.pool1 = nn.MaxPool1d(2)
                self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
                self.pool2 = nn.MaxPool1d(2)
                self.lstm1 = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
                self.lstm2 = nn.LSTM(256, 64, batch_first=True)
                self.fc1 = nn.Linear(64, 64)
                self.dropout = nn.Dropout(0.5)
                self.fc2 = nn.Linear(64, num_classes)

            def forward(self, x):
                x = F.relu(self.conv1(x))
                x = self.pool1(x)
                x = F.relu(self.conv2(x))
                x = self.pool2(x)
                x = x.permute(0, 2, 1)  # (batch, seq_len, features)
                x, _ = self.lstm1(x)
                x, _ = self.lstm2(x)
                x = x[:, -1, :]  # Take last output
                x = F.relu(self.fc1(x))
                x = self.dropout(x)
                x = self.fc2(x)
                return x

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = CNNLSTMModel(num_classes=8)
        model.to(self.device)
        model.eval()
        return model

    def extract_features(self, audio_path, sr=22050):
        y, sr = librosa.load(audio_path, sr=sr)

        # Extract MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

        # Extract other features
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        mel = librosa.feature.melspectrogram(y=y, sr=sr)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        tonnetz = librosa.feature.tonnetz(y=y, sr=sr)

        # Combine features
        features = np.vstack([mfccs, chroma, mel, contrast, tonnetz])

        # Normalize
        features = (features - np.mean(features)) / np.std(features)

        return features.T  # Transpose for time-major format

    def predict_emotion(self, audio_path):
        features = self.extract_features(audio_path)
        features = torch.tensor(features, dtype=torch.float32).unsqueeze(0).permute(0, 2, 1).to(self.device)  # (batch, channels, seq_len)

        with torch.no_grad():
            outputs = self.model(features)
            probabilities = F.softmax(outputs, dim=1)
            confidence, emotion_idx = torch.max(probabilities, 1)
            confidence = confidence.item()
            emotion_idx = emotion_idx.item()

        return {
            'emotion': self.emotions[emotion_idx],
            'confidence': float(confidence),
            'all_predictions': {self.emotions[i]: float(probabilities[0][i].item()) for i in range(len(self.emotions))}
        }

    def train_model(self, dataset_path, epochs=50):
        # Placeholder for training on RAVDESS dataset
        print("Training voice emotion model...")
        # Load RAVDESS dataset, extract features, train model
        # self.model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs)
        # self.model.save_weights(self.model_path)
        print("Voice model training completed (placeholder)")
