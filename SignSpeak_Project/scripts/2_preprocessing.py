import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
import joblib

# --- CONFIGURATION ---
DATASET_PATH = os.path.join("data", "custom_dataset.csv")
ENCODER_PATH = os.path.join("models", "label_encoder.pkl")
PROCESSED_DATA_PATH = os.path.join("data", "processed_data.npz")

def main():
    print("=== SignSpeak Preprocessing ===")
    
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset not found at {DATASET_PATH}")
        return

    # Load data
    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded {len(df)} samples from {DATASET_PATH}")
    
    # Check for empty data
    if df.empty:
        print("Error: Dataset is empty.")
        return

    # Separate features and labels
    # Assuming 'label' is the first column, and others are x0, y0, z0...
    X = df.drop('label', axis=1).values
    y = df['label'].values

    # Clean data: drop rows with NaN values
    initial_len = len(X)
    mask = ~np.any(np.isnan(X), axis=1)
    X = X[mask]
    y = y[mask]
    
    if len(X) < initial_len:
        print(f"Cleaned {initial_len - len(X)} rows with missing values.")

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    print(f"Labels encoded: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")

    # Ensure models directory exists
    os.makedirs("models", exist_ok=True)

    # Save the encoder for use in inference
    joblib.dump(label_encoder, ENCODER_PATH)
    print(f"Label Encoder saved to {ENCODER_PATH}")

    # Save processed data as a compressed numpy file
    np.savez_compressed(PROCESSED_DATA_PATH, X=X, y=y_encoded)
    print(f"Processed data saved to {PROCESSED_DATA_PATH}")
    
    print("\nPreprocessing finished successfully.")

if __name__ == "__main__":
    main()
