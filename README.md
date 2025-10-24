# Advanced Multimodal Emotion Detection System

A comprehensive Python-based system for detecting human emotions from both facial expressions and voice input using deep learning techniques.

## Features

- **Facial Emotion Detection**: Real-time detection of 7 emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) from webcam or images using MobileNetV2
- **Voice Emotion Recognition**: Emotion detection from audio files using CNN-LSTM architecture trained on RAVDESS dataset
- **Multimodal Integration**: Combines face and voice predictions for more accurate emotion detection
- **Real-time Processing**: Optimized for live webcam feed with emotion trend visualization
- **Web Interface**: Streamlit-based demo application for easy testing
- **Cross-platform**: Compatible with Windows, macOS, and Linux

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd multimodal-emotion-detection
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training Models

Train the face emotion model:
```bash
python train_face_model.py
```

Train the voice emotion model:
```bash
python train_voice_model.py
```

### Running the Demo App

```bash
streamlit run app.py
```

### Using as a Library

```python
from src.multimodal import MultimodalEmotionDetector

detector = MultimodalEmotionDetector()

# Detect emotion from image and audio
result = detector.detect_multimodal_emotion(
    image_path='path/to/image.jpg',
    audio_path='path/to/audio.wav'
)

print(f"Detected emotion: {result['final_emotion']} (confidence: {result['confidence']:.2f})")
```

## Project Structure

```
├── app.py                      # Streamlit web application
├── requirements.txt            # Python dependencies
├── train_face_model.py         # Face model training script
├── train_voice_model.py        # Voice model training script
├── src/
│   ├── __init__.py
│   ├── face_detection.py       # Face emotion detection module
│   ├── voice_detection.py      # Voice emotion detection module
│   └── multimodal.py           # Multimodal integration
├── models/                     # Trained model weights
├── utils/
│   ├── __init__.py
│   └── data_loader.py          # Dataset loading utilities
└── README.md
```

## Models and Datasets

### Face Emotion Detection
- **Model**: MobileNetV2 fine-tuned for emotion classification
- **Dataset**: FER2013 (Facial Expression Recognition 2013)
- **Emotions**: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral

### Voice Emotion Recognition
- **Model**: CNN-LSTM architecture
- **Dataset**: RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)
- **Emotions**: Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised

## Performance Optimization

- MobileNetV2 for lightweight, fast inference
- Real-time face detection using OpenCV Haar cascades
- Efficient audio feature extraction with Librosa
- GPU acceleration support (if available)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- FER2013 dataset by Pierre-Luc Carrier and Aaron Courville
- RAVDESS dataset by Steven Livingstone and Frank Russo
- TensorFlow/Keras for deep learning framework
- OpenCV for computer vision
- Librosa for audio processing
