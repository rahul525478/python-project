import streamlit as st
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from datetime import datetime
import time
import os

# Import custom modules
from src.face_detection import FaceEmotionDetector
from src.voice_detection import VoiceEmotionDetector
from src.multimodal import MultimodalEmotionDetector

st.set_page_config(page_title="Multimodal Emotion Detection", layout="wide")

def main():
    st.title("🎭 Advanced Multimodal Emotion Detection System")

    # Initialize detectors
    face_detector = FaceEmotionDetector()
    voice_detector = VoiceEmotionDetector()
    multimodal_detector = MultimodalEmotionDetector()

    # Sidebar for navigation
    page = st.sidebar.selectbox("Choose Mode", ["Real-time Webcam", "Image Upload", "Voice Analysis", "Multimodal Demo"])

    if page == "Real-time Webcam":
        realtime_webcam(face_detector)
    elif page == "Image Upload":
        image_upload(face_detector)
    elif page == "Voice Analysis":
        voice_analysis(voice_detector)
    elif page == "Multimodal Demo":
        multimodal_demo(multimodal_detector)

def realtime_webcam(face_detector):
    st.header("Real-time Face Emotion Detection")

    run = st.checkbox('Start Webcam')
    FRAME_WINDOW = st.image([])

    if run:
        cap = cv2.VideoCapture(0)
        emotion_history = []

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to capture frame")
                break

            # Detect emotions
            processed_frame, emotions = face_detector.detect_emotions(frame)

            # Update history
            timestamp = datetime.now()
            for emotion in emotions:
                emotion_history.append({
                    'time': timestamp,
                    'emotion': emotion['label'],
                    'confidence': emotion['confidence']
                })

            # Display frame
            FRAME_WINDOW.image(processed_frame, channels='BGR')

            # Show current emotions
            if emotions:
                st.subheader("Detected Emotions:")
                for i, emotion in enumerate(emotions):
                    st.write(f"Face {i+1}: {emotion['label']} ({emotion['confidence']:.2f})")

            # Emotion trend chart
            if len(emotion_history) > 10:
                show_emotion_trend(emotion_history[-50:])  # Last 50 detections

            time.sleep(0.1)

        cap.release()

def image_upload(face_detector):
    st.header("Image Emotion Detection")

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)

        # Detect emotions
        processed_img, emotions = face_detector.detect_emotions(img_array)

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption='Original Image', use_column_width=True)

        with col2:
            st.image(processed_img, caption='Processed Image', use_column_width=True)

        if emotions:
            st.subheader("Detected Emotions:")
            for i, emotion in enumerate(emotions):
                st.write(f"Face {i+1}: {emotion['label']} ({emotion['confidence']:.2f})")

def voice_analysis(voice_detector):
    st.header("Voice Emotion Analysis")

    uploaded_file = st.file_uploader("Upload an audio file", type=["wav", "mp3", "flac"])

    if uploaded_file is not None:
        # Save uploaded file temporarily
        with open("temp_audio.wav", "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.audio(uploaded_file)

        if st.button("Analyze Emotion"):
            with st.spinner("Analyzing..."):
                result = voice_detector.predict_emotion("temp_audio.wav")

            st.success("Analysis Complete!")
            st.subheader(f"Detected Emotion: {result['emotion'].title()}")
            st.write(f"Confidence: {result['confidence']:.2f}")

            # Show all predictions
            st.subheader("All Predictions:")
            for emotion, conf in result['all_predictions'].items():
                st.write(f"{emotion.title()}: {conf:.3f}")

        # Clean up
        if os.path.exists("temp_audio.wav"):
            os.remove("temp_audio.wav")

def multimodal_demo(multimodal_detector):
    st.header("Multimodal Emotion Detection")

    col1, col2 = st.columns(2)

    with col1:
        image_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="multimodal_image")
        if image_file is not None:
            image = Image.open(image_file)
            st.image(image, caption='Uploaded Image', use_column_width=True)

    with col2:
        audio_file = st.file_uploader("Upload an audio file", type=["wav", "mp3", "flac"], key="multimodal_audio")
        if audio_file is not None:
            st.audio(audio_file)

    if image_file is not None and audio_file is not None:
        # Save files temporarily
        with open("temp_multimodal_image.jpg", "wb") as f:
            f.write(image_file.getbuffer())

        with open("temp_multimodal_audio.wav", "wb") as f:
            f.write(audio_file.getbuffer())

        if st.button("Analyze Multimodal Emotion"):
            with st.spinner("Analyzing both modalities..."):
                result = multimodal_detector.detect_multimodal_emotion(
                    image_path="temp_multimodal_image.jpg",
                    audio_path="temp_multimodal_audio.wav"
                )

            st.success("Multimodal Analysis Complete!")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Final Emotion", result['final_emotion'])
                st.metric("Confidence", f"{result['confidence']:.2f}")

            with col2:
                st.subheader("Face Analysis")
                st.write(f"Emotion: {result.get('face_emotion', 'N/A')}")
                st.write(f"Confidence: {result.get('face_confidence', 0):.2f}")

            with col3:
                st.subheader("Voice Analysis")
                st.write(f"Emotion: {result.get('voice_emotion', 'N/A')}")
                st.write(f"Confidence: {result.get('voice_confidence', 0):.2f}")

        # Clean up
        for temp_file in ["temp_multimodal_image.jpg", "temp_multimodal_audio.wav"]:
            if os.path.exists(temp_file):
                os.remove(temp_file)

def show_emotion_trend(emotion_history):
    st.subheader("Emotion Trend")

    # Count emotions over time
    emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    emotion_counts = {emotion: [] for emotion in emotions}

    # Group by time windows
    time_windows = []
    current_window = []
    window_size = 10  # 10 detections per window

    for i, entry in enumerate(emotion_history):
        current_window.append(entry['emotion'])
        if (i + 1) % window_size == 0 or i == len(emotion_history) - 1:
            counts = {emotion: current_window.count(emotion) for emotion in emotions}
            for emotion in emotions:
                emotion_counts[emotion].append(counts[emotion])
            time_windows.append(f"Window {len(time_windows)+1}")
            current_window = []

    # Create plotly chart
    fig = go.Figure()
    for emotion in emotions:
        fig.add_trace(go.Scatter(x=time_windows, y=emotion_counts[emotion],
                                mode='lines+markers', name=emotion))

    fig.update_layout(title='Emotion Frequency Over Time',
                     xaxis_title='Time Window',
                     yaxis_title='Frequency')
    st.plotly_chart(fig)

if __name__ == "__main__":
    main()
