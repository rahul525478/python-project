import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os

class FaceEmotionDetector:
    def __init__(self):
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.model = self._build_model()
        self.model_path = 'models/face_emotion_model.h5'

        # Load or train model
        if os.path.exists(self.model_path):
            self.model.load_weights(self.model_path)
        else:
            print("Warning: Pre-trained model not found. Using untrained model.")

    def _build_model(self):
        # Use MobileNetV2 from torchvision
        self.base_model = models.mobilenet_v2(pretrained=True)
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.base_model.last_channel, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 7)
        )

        # Freeze base layers
        for param in self.base_model.parameters():
            param.requires_grad = False

        # Unfreeze classifier
        for param in self.base_model.classifier.parameters():
            param.requires_grad = True

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.base_model.to(self.device)
        self.base_model.eval()

        return self.base_model

    def preprocess_face(self, face_img):
        # Convert to PIL Image for torchvision transforms
        if isinstance(face_img, np.ndarray):
            face_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))

        # Define transforms
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        return transform(face_img).unsqueeze(0).to(self.device)

    def detect_emotions(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        emotions = []
        processed_image = image.copy()

        for (x, y, w, h) in faces:
            face_roi = image[y:y+h, x:x+w]
            processed_face = self.preprocess_face(face_roi)

            with torch.no_grad():
                outputs = self.base_model(processed_face)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, emotion_idx = torch.max(probabilities, 1)
                confidence = confidence.item()
                emotion_idx = emotion_idx.item()

            emotion_label = self.emotions[emotion_idx]

            emotions.append({
                'label': emotion_label,
                'confidence': float(confidence),
                'bbox': (x, y, w, h)
            })

            # Draw rectangle and label
            cv2.rectangle(processed_image, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(processed_image, f"{emotion_label}: {confidence:.2f}",
                       (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

        return processed_image, emotions

    def train_model(self, train_data, val_data, epochs=10):
        # Placeholder for training method
        # In a real implementation, you'd load FER2013 or similar dataset
        print("Training face emotion model...")
        # self.model.fit(train_data, validation_data=val_data, epochs=epochs)
        # self.model.save_weights(self.model_path)
        print("Model training completed (placeholder)")
