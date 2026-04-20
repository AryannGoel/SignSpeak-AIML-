# SignSpeak Project: Line-by-Line Explanation

This document provides a detailed, line-by-line explanation of every script in the SignSpeak project.

---

## 1. `scripts/1_data_collection.py`
This script uses your webcam and MediaPipe to capture hand landmarks and save them to a CSV file.

- **Lines 1-5**: Import necessary libraries. `cv2` for webcam/GUI, `mediapipe` for AI detection, `csv` for file saving, `os` for paths, and `numpy` for data math.
- **Lines 8-9**: Specifically import the newer MediaPipe "Tasks" API for hand detection.
- **Lines 12-14**: Define paths for the AI model file, the data folder, and the CSV file.
- **Lines 17-18**: Create the `data/` and `models/` folders if they don't already exist.
- **Lines 23-30**: Set up the CSV header (e.g., `label`, `x0`, `y0`, `z0`...). If the file is empty, it writes this header first.
- **Lines 33-39**: Initialize the MediaPipe hand detector using the `hand_landmarker.task` file.
- **Line 50**: Open the webcam (`VideoCapture(0)`).
- **Lines 52-58**: Start a loop to read frames from the webcam. `cv2.flip` mirrors the image so it's intuitive to use.
- **Line 61**: Convert the BGR image (OpenCV default) to RGB (MediaPipe default).
- **Line 64**: Run the AI detector on the image to find hand landmarks.
- **Lines 70-80**: If hands were detected, loop through them and draw small green circles on the fingers for visual feedback.
- **Lines 83-97**: Listen for keys 'A', 'B', or 'C'. If pressed, extract all 21 landmark coordinates (X, Y, Z) and append them as a new row in `custom_dataset.csv`.
- **Line 99**: Show the live window.
- **Lines 105-107**: Clean up: release the webcam, close windows, and shut down the detector.

---

## 2. `scripts/2_preprocessing.py`
This script cleans the raw data and prepares it for the machine learning model.

- **Lines 1-5**: Import Pandas (for tables), NumPy, and Scikit-Learn tools.
- **Lines 8-10**: Define paths for the input CSV and the output processed files.
- **Lines 20-21**: Load the `custom_dataset.csv` into a Pandas DataFrame.
- **Lines 30-31**: Split the table: `X` contains the landmark numbers (features), and `y` contains the letters (labels).
- **Lines 34-40**: Remove any rows that have missing data (NaN) to prevent errors during training.
- **Lines 43-46**: Use `LabelEncoder` to convert letters like 'A', 'B', 'C' into numbers like 0, 1, 2. Machine learning models work better with numbers.
- **Line 52**: Save the encoding rules to `label_encoder.pkl` so the inference script knows that 0 = 'A'.
- **Line 56**: Save the final `X` and `y` into a compressed file `processed_data.npz` for the training script.

---

## 3. `scripts/3_model_training.py`
This script trains the "brain" of the project using the processed data.

- **Lines 3-6**: Import Scikit-Learn's `RandomForestClassifier` and evaluation tools.
- **Lines 20-22**: Load the `X` and `y` we saved in the preprocessing step.
- **Lines 27-36**: Split the data into a **Training Set** (80%) and a **Testing Set** (20%). If the dataset is too small (less than 15 samples), it skips the split and uses everything for training.
- **Lines 40-41**: Initialize a Random Forest model (a collection of decision trees) and "fit" (train) it on the data.
- **Lines 44-49**: Test the model on the testing set and print out how accurate it is.
- **Line 52**: Save the fully trained model to `sign_language_model.pkl`.

---

## 4. `scripts/4_live_inference.py`
The final script that uses your trained model to recognize signs in real-time.

- **Lines 17-24**: Initialize the MediaPipe hand detector again (same as in collection).
- **Lines 30-33**: Load your trained logic (`sign_language_model.pkl`) and the letter-to-number rules (`label_encoder.pkl`).
- **Lines 43-55**: Capture webcam frames and detect hand landmarks.
- **Lines 58-62**: Draw the landmarks on the screen (blue circles).
- **Lines 67-69**: Extract the coordinates from the detected hand just like we did during collection.
- **Lines 73-76**: Feed those 63 coordinates (21 points * X,Y,Z) into the Random Forest model to get a numeric prediction (e.g., 0).
- **Line 76**: Translate that number back into a letter using the Label Encoder (e.g., 0 -> 'A').
- **Lines 78-79**: Calculate the confidence/probability of the prediction.
- **Lines 82-88**: Display the result ("Sign: A (95.4%)") right next to the hand in the webcam window.
- **Line 90**: Show the final output frame.

---

## 5. `requirements.txt`
This is a list of all the software "dependencies" your project needs to run (OpenCV, MediaPipe, Pandas, etc.).

## 6. `data/custom_dataset.csv`
- **First Column (`label`)**: The target letter you performed.
- **Remaining Columns (`x0, y0, z0...`)**: The 3D coordinates relative to your webcam frame for every finger joint. There are 21 joints, so 63 numeric columns in total.
