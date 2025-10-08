# SVM based CV learning
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Dataset loader
# -----------------------------
def load_dataset(main_root="./cam_data", size=(128, 128)):
    X, y = [], []
    for scene_variant in os.listdir(main_root):
        scene_path = os.path.join(main_root, scene_variant)
        if not os.path.isdir(scene_path):
            continue

        # Label = remove trailing digits (grass1 -> grass, forest2 -> forest)
        label = ''.join([c for c in scene_variant if not c.isdigit()])

        for file in os.listdir(scene_path):
            if file.startswith("frame") and file.endswith(".png"):
                img_path = os.path.join(scene_path, file)
                img = cv2.imread(img_path, cv2.IMREAD_COLOR)
                img = cv2.resize(img, size)

                X.append(img.flatten())
                y.append(label)

    return np.array(X), np.array(y)


# -----------------------------
# Main training pipeline
# -----------------------------
def main():
    print("Loading dataset...")
    X, y = load_dataset("./cam_data", size=(128, 128))
    print(f"Loaded {len(X)} samples across {len(set(y))} scene classes")

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("Training classifier...")
    clf = SVC(kernel="linear", probability=True)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=clf.classes_, yticklabels=clf.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Scene Classification Confusion Matrix")
    plt.show()

    # Save model
    import joblib
    joblib.dump(clf, "scene_classifier.pkl")
    print("Model saved to scene_classifier.pkl")


if __name__ == "__main__":
    main()
