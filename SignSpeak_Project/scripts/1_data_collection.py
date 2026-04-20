import cv2
import mediapipe as mp
import csv
import os
import numpy as np

# MediaPipe Tasks imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- CONFIGURATION ---
MODEL_PATH = os.path.join("models", "hand_landmarker.task")
DATASET_DIR = "data"
CSV_FILE_NAME = "custom_dataset.csv"

# Ensure directories exist
os.makedirs(DATASET_DIR, exist_ok=True)

os.makedirs("models", exist_ok=True)

csv_file_path = os.path.join(DATASET_DIR, CSV_FILE_NAME)

# Set up header for CSV if it's empty or doesn't exist
header = ['label']
for i in range(21):
    header.extend([f'x{i}', f'y{i}', f'z{i}'])

if not os.path.exists(csv_file_path) or os.path.getsize(csv_file_path) == 0:
    with open(csv_file_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)

# Initialize Hand Landmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE, # Using IMAGE mode for synchronous processing
    num_hands=2
)
detector = vision.HandLandmarker.create_from_options(options)

print(f"Data will be saved to: {csv_file_path}")
print("\n--------- INSTRUCTIONS ---------")
print("Press specific keys to capture snapshot data for that sign:")
print(" - 'A' to save a frame as 'A'")
print(" - 'B' to save a frame as 'B'")
print(" - 'C' to save a frame as 'C'")
print(" - 'Q' to quit")
print("--------------------------------\n")

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to read from camera.")
        break
        
    frame = cv2.flip(frame, 1) # Mirror the image
    
    # Convert OpenCV image (BGR) to MediaPipe Image (RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    # Detect hand landmarks from the input image
    detection_result = detector.detect(mp_image)
    
    # Listen for key presses
    key = cv2.waitKey(1) & 0xFF
    
    # Draw landmarks and process results
    if detection_result.hand_landmarks:
        for idx in range(len(detection_result.hand_landmarks)):
            hand_landmarks = detection_result.hand_landmarks[idx]
            
            # Draw landmarks manually since mp_draw depends on legacy solutions
            # However, for data collection, we mostly care about the extraction
            # We'll draw some circles for visual feedback
            for landmark in hand_landmarks:
                h, w, c = frame.shape
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), cv2.FILLED)
            
            # Save data if 'a', 'b', or 'c' is pressed
            if key in [ord('a'), ord('b'), ord('c')]:
                label = chr(key).upper()
                row = [label]
                
                # Extract the 21 coordinate points
                for lm in hand_landmarks:
                    row.extend([lm.x, lm.y, lm.z])
                    
                # Append to CSV
                with open(csv_file_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(row)
                
                cv2.putText(frame, f"Saved: {label}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                print(f"Saved frame for label: {label}")

    cv2.imshow("SignSpeak Data Collection (Tasks API)", frame)
    
    if key == ord('q'):
        print("Exiting Data Collection...")
        break

cap.release()
cv2.destroyAllWindows()
detector.close()