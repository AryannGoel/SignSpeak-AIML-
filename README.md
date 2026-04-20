# 🤟 SignSpeak AI: Real-Time Sign Language Recognition

SignSpeak is a robust machine learning project designed to bridige the communication gap by recognizing hand gestures and translating them into text in real-time. Using **MediaPipe's** advanced hand tracking and a **Scikit-Learn** Random Forest classifier, this project provides a complete end-to-end pipeline from data collection to live inference.

## ✨ Features

-   **Real-Time Detection**: Utilizes MediaPipe's "Tasks" API for high-performance, low-latency hand landmark extraction.
-   **Custom Data Pipeline**: Includes scripts to capture your own hand gesture data directly via webcam.
-   **Robust Classification**: Features a Random Forest model trained on 3D landmark coordinates for stable and accurate recognition.
-   **Interactive Feedback**: Visualizes hand landmarks and displays prediction confidence real-time on your webcam feed.

## 🛠️ Tech Stack

-   **AI/ML**: MediaPipe Hands, Scikit-Learn (Random Forest)
-   **Computer Vision**: OpenCV (cv2)
-   **Data Engineering**: Pandas, NumPy
-   **Language**: Python 3.x

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python installed. We recommend using a virtual environment to manage dependencies.

### 2. Install Dependencies
Install the required libraries using the provided `requirements.txt`:
```bash
pip install -r SignSpeak_Project/requirements.txt
```

### 3. Repository Contents
This repository is fully self-contained. It includes:
- **`custom_dataset.csv`**: Sample landmark data.
- **`hand_landmarker.task`**: The required MediaPipe hand detection model.
- **`sign_language_model.pkl`**: A pre-trained Random Forest classifier.

You can jump straight to **Step 4** in the [Usage](#-how-to-use) section to try the live inference immediately!

---

## 📂 Project Structure

-   `SignSpeak_Project/`
    -   `scripts/`: Core logic and execution scripts.
        -   `1_data_collection.py`: Capture landmark data and save to CSV.
        -   `2_preprocessing.py`: Clean data and encode labels into numeric format.
        -   `3_model_training.py`: Train the Random Forest classifier.
        -   `4_live_inference.py`: Run real-time recognition using your trained model.
    -   `data/`: Directory for storing the `custom_dataset.csv`.
    -   `models/`: Stores trained `.pkl` models and MediaPipe task files.
    -   `EXPLANATION.md`: A detailed line-by-line breakdown of how the code works.

---

## 📖 How to Use

### Step 1: Collect Data
Run the collection script. Position your hand in front of the webcam and press keys (e.g., **A**, **B**, **C**) to save landmark coordinates for that specific label.
```bash
python SignSpeak_Project/scripts/1_data_collection.py
```

### Step 2: Preprocess
Clean the raw data and prepare it for the model.
```bash
python SignSpeak_Project/scripts/2_preprocessing.py
```

### Step 3: Train the Model
Train the Random Forest "brain" on your collected data.
```bash
python SignSpeak_Project/scripts/3_model_training.py
```

### Step 4: Live Translation
Launch the inference script to see the model recognize your signs in real-time!
```bash
python SignSpeak_Project/scripts/4_live_inference.py
```

## 📜 Deep Dive
If you want to understand every line of code in this project, please refer to the [EXPLANATION.md](SignSpeak_Project/EXPLANATION.md) included in the project directory.

---
Built with ❤️ for accessible technology.
