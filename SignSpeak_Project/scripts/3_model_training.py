import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# --- CONFIGURATION ---
PROCESSED_DATA_PATH = os.path.join("data", "processed_data.npz")
MODEL_SAVE_PATH = os.path.join("models", "sign_language_model.pkl")

def main():
    print("=== SignSpeak Model Training ===")
    
    if not os.path.exists(PROCESSED_DATA_PATH):
        print(f"Error: Processed data not found at {PROCESSED_DATA_PATH}. Run scripts/2_preprocessing.py first.")
        return

    # Load data
    data = np.load(PROCESSED_DATA_PATH)
    X = data['X']
    y = data['y']
    
    print(f"Dataset size: {len(X)} samples")

    # Split into train and test sets
    if len(X) < 15:
        print("Warning: Dataset is very small. Training on the entire dataset without splitting.")
        X_train, X_test, y_train, y_test = X, X, y, y # Use same data for training and 'testing' just to verify it runs
    else:
        # We use a 80-20 split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, 
            stratify=y if len(np.unique(y)) > 1 else None
        )
        print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")

    # Initialize and train Model
    # Random Forest is usually very effective for landmark coordinates
    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(X_train, y_train)

    # Evaluate the model
    y_pred = classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save the model
    joblib.dump(classifier, MODEL_SAVE_PATH)
    print(f"\nTrained model saved to {MODEL_SAVE_PATH}")
    
    print("\nTraining finished successfully.")

if __name__ == "__main__":
    main()
