import numpy as np
from .face_detection import FaceEmotionDetector
from .voice_detection import VoiceEmotionDetector

class MultimodalEmotionDetector:
    def __init__(self):
        self.face_detector = FaceEmotionDetector()
        self.voice_detector = VoiceEmotionDetector()

        # Emotion mapping between modalities
        self.face_emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.voice_emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

        # Unified emotion labels
        self.unified_emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

    def combine_predictions(self, face_result, voice_result):
        """
        Combine face and voice emotion predictions using weighted average
        """
        # Map voice emotions to face emotions
        voice_to_face_mapping = {
            'neutral': 'Neutral',
            'calm': 'Neutral',
            'happy': 'Happy',
            'sad': 'Sad',
            'angry': 'Angry',
            'fearful': 'Fear',
            'disgust': 'Disgust',
            'surprised': 'Surprise'
        }

        # Get face predictions
        face_emotion = face_result['label']
        face_confidence = face_result['confidence']

        # Get voice predictions
        voice_emotion = voice_result['emotion']
        voice_confidence = voice_result['confidence']

        # Map voice to unified emotion
        unified_voice_emotion = voice_to_face_mapping.get(voice_emotion, 'Neutral')

        # Calculate combined confidence
        # Weight face detection higher (0.6) than voice (0.4) as it's more reliable
        face_weight = 0.6
        voice_weight = 0.4

        combined_confidences = {}

        for emotion in self.unified_emotions:
            face_conf = face_confidence if emotion == face_emotion else 0
            voice_conf = voice_confidence if emotion == unified_voice_emotion else 0
            combined_confidences[emotion] = face_weight * face_conf + voice_weight * voice_conf

        # Get the emotion with highest combined confidence
        final_emotion = max(combined_confidences, key=combined_confidences.get)
        final_confidence = combined_confidences[final_emotion]

        return {
            'final_emotion': final_emotion,
            'confidence': final_confidence,
            'face_emotion': face_emotion,
            'face_confidence': face_confidence,
            'voice_emotion': unified_voice_emotion,
            'voice_confidence': voice_confidence,
            'all_confidences': combined_confidences
        }

    def detect_multimodal_emotion(self, image_path=None, audio_path=None, image_array=None):
        """
        Detect emotion from both modalities
        """
        face_result = None
        voice_result = None

        if image_path or image_array is not None:
            if image_path:
                import cv2
                image = cv2.imread(image_path)
            else:
                image = image_array

            _, face_results = self.face_detector.detect_emotions(image)
            if face_results:
                # Use the most confident face detection
                face_result = max(face_results, key=lambda x: x['confidence'])

        if audio_path:
            voice_result = self.voice_detector.predict_emotion(audio_path)

        if face_result and voice_result:
            return self.combine_predictions(face_result, voice_result)
        elif face_result:
            return {
                'final_emotion': face_result['label'],
                'confidence': face_result['confidence'],
                'modality': 'face_only'
            }
        elif voice_result:
            return {
                'final_emotion': voice_result['emotion'],
                'confidence': voice_result['confidence'],
                'modality': 'voice_only'
            }
        else:
            return {
                'final_emotion': 'Unknown',
                'confidence': 0.0,
                'modality': 'none'
            }
