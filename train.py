"""
train.py
-----------------------------
Fake News Detection Training
-----------------------------
Loads the dataset
Preprocesses text
Creates TF-IDF features
Trains Machine Learning models
Evaluates models
Saves the best model
"""

import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

from utils import clean_text

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)


def train_model():

    print("=" * 60)
    print("Loading Dataset...")
    print("=" * 60)

    # -------------------------
    # Load Dataset
    # -------------------------

    fake = pd.read_csv("Dataset/Fake.csv")
    true = pd.read_csv("Dataset/True.csv")

    fake.columns = fake.columns.str.strip()
    true.columns = true.columns.str.strip()

    fake["label"] = 0
    true["label"] = 1

    news = pd.concat([fake, true], ignore_index=True)

    # Shuffle Dataset
    news = news.sample(frac=1, random_state=42).reset_index(drop=True)

    print("Dataset Loaded Successfully")
    print("Total Articles :", len(news))

# -------------------------
# Dataset Distribution Graph
# -------------------------

    print("\nGenerating Dataset Distribution Graph...")

    label_counts = news["label"].value_counts()

    plt.figure(figsize=(6, 5))

    bars = plt.bar(
        ["Fake News", "Real News"],
        [label_counts[0], label_counts[1]]
    )

    plt.title("Dataset Distribution")
    plt.xlabel("News Category")
    plt.ylabel("Number of Articles")

    # Display values on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 100,
            str(int(height)),
            ha="center",
            fontsize=10
        )

    plt.tight_layout()

    plt.savefig("dataset_distribution.png", dpi=300)

    plt.show()

    print("Dataset Distribution Graph Saved!")

    # -------------------------
    # Dataset Information
    # -------------------------

    print("\nDataset Shape")
    print(news.shape)

    print("\nMissing Values")

    print(news.isnull().sum())

    # -------------------------
    # Clean Text
    # -------------------------

    print("\nCleaning News Articles...")

    news["content"] = news["title"].fillna("") + " " + news["text"].fillna("")

    news["clean_text"] = news["content"].apply(clean_text)

    X = news["clean_text"]

    y = news["label"]

    # -------------------------
    # TF-IDF
    # -------------------------

    print("\nCreating TF-IDF Features...")

    vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
    )

    X = vectorizer.fit_transform(X)

    print("Feature Matrix Shape :", X.shape)

    # -------------------------
    # Train Test Split
    # -------------------------

    X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

    print("\nTraining Samples :", X_train.shape[0])
    print("Testing Samples  :", X_test.shape[0])

        # -------------------------
    # Train Machine Learning Models
    # -------------------------

    print("\n" + "=" * 60)
    print("TRAINING MACHINE LEARNING MODELS")
    print("=" * 60)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC()
    }

    best_model = None
    best_model_name = ""
    best_accuracy = 0

    results = []

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        prediction = model.predict(X_test)

        accuracy = accuracy_score(y_test, prediction)

        results.append((name, accuracy))

        print(f"{name} Accuracy : {accuracy * 100:.2f}%")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name

    # -------------------------
    # Final Results
    # -------------------------

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    for name, accuracy in results:
        print(f"{name:25} : {accuracy * 100:.2f}%")

    print("\nBest Model :", best_model_name)
    print(f"Best Accuracy : {best_accuracy * 100:.2f}%")

    # -------------------------
    # Detailed Evaluation
    # -------------------------

    print("\nGenerating Detailed Evaluation...")

    y_pred = best_model.predict(X_test)


    print("\nPrediction Distribution")
    print(np.unique(y_pred, return_counts=True))

    print("\nClassification Report\n")

    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix\n")

    cm = confusion_matrix(y_test, y_pred)

    print(cm)

    # -------------------------
    # Plot Confusion Matrix
    # -------------------------

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Fake", "Real"]
    )

    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")

    plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")

    plt.show()

    print("Confusion Matrix Graph Saved!")

    # -------------------------
    # Save Best Model
    # -------------------------

    print("\nSaving Best Model...")

    joblib.dump(best_model, "model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")

    print("Model saved as model.pkl")
    print("Vectorizer saved as vectorizer.pkl")

    # -------------------------
    # Accuracy Comparison Graph
    # -------------------------


    model_names = [x[0] for x in results]
    accuracies = [x[1] * 100 for x in results]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(model_names, accuracies)

    plt.title("Machine Learning Model Comparison")
    plt.xlabel("Models")
    plt.ylabel("Accuracy (%)")

    plt.ylim(90, 100)

    # Display accuracy on top of bars
    for bar, acc in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            acc + 0.2,
            f"{acc:.2f}%",
            ha="center",
            fontsize=10
        )

    plt.tight_layout()

    plt.savefig("model_accuracy.png")

    plt.show()

    # -------------------------
    # Training Completed
    # -------------------------

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Best Model      : {best_model_name}")
    print(f"Accuracy        : {best_accuracy * 100:.2f}%")
    print("Saved Model     : model.pkl")
    print("Saved Vectorizer: vectorizer.pkl")
    print("Graph Saved     : model_accuracy.png")

if __name__ == "__main__":
    train_model()