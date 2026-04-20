import cv2
import mediapipe as mp
import csv
import os
import numpy as np
import joblib 

# MediaPipe Tasks imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- CONFIGURATION ---
MODEL_PATH = os.path.join("models", "hand_landmarker.task")
TRAINED_MODEL_PATH = os.path.join("models", "sign_language_model.pkl")
ENCODER_PATH = os.path.join("models", "label_encoder.pkl")

# Initialize Hand Landmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2
)
detector = vision.HandLandmarker.create_from_options(options)

# Load the trained model and label encoder
model = None
label_encoder = None

if os.path.exists(TRAINED_MODEL_PATH) and os.path.exists(ENCODER_PATH):
    model = joblib.load(TRAINED_MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    print("Trained model and Label Encoder loaded successfully.")
else:
    print("Warning: Trained model or Label Encoder not found.")
    print("Please run scripts/2_preprocessing.py and scripts/3_model_training.py first.")

cap = cv2.VideoCapture(0)

print("\n=== SignSpeak Live Inference ===")
print("Press 'Q' to quit.\n")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
        
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    # Convert OpenCV image to MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    # Detect hand landmarks
    detection_result = detector.detect(mp_image)
    
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            # Draw landmarks
            for landmark in hand_landmarks:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 3, (255, 0, 0), cv2.FILLED)
            
            # Predict if model and encoder are available
            if model and label_encoder:
                # Extract features (21 landmarks * 3 coords)
                features = []
                for lm in hand_landmarks:
                    features.extend([lm.x, lm.y, lm.z])
                
                # Make prediction
                # Ensure input is 2D
                features_arr = np.array(features).reshape(1, -1)
                
                prediction_idx = model.predict(features_arr)[0]
                prediction_label = label_encoder.inverse_transform([prediction_idx])[0]
                
                probabilities = model.predict_proba(features_arr)
                confidence = np.max(probabilities)
                
                # Display prediction
                text = f"Sign: {prediction_label} ({confidence*100:.1f}%)"
                
                # Get coordinates for text display (near the first landmark)
                tx, ty = int(hand_landmarks[0].x * w), int(hand_landmarks[0].y * h) - 20
                
                cv2.putText(frame, text, (max(10, tx), max(30, ty)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("SignSpeak Live Inference", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()
