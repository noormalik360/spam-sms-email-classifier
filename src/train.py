
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "processed_sms.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("SPAM CLASSIFIER - MODEL TRAINING")
print("=" * 45)

# Load processed dataset
df = pd.read_csv(DATA_PATH)

# Remove missing and empty values
df = df.dropna(subset=["cleaned_message", "label_encoded"])

df["cleaned_message"] = df["cleaned_message"].astype(str).str.strip()
df = df[df["cleaned_message"] != ""]

# Features and target
X = df["cleaned_message"]
y = df["label_encoded"].astype(int)

print("\nTotal valid messages:", len(df))

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# TF-IDF Vectorization
print("\nConverting text into numerical features...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF conversion completed!")
print("Number of features:", len(vectorizer.get_feature_names_out()))

# Train Naive Bayes classifier
print("\nTraining Naive Bayes model...")

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

print("Model training completed!")

# Generate predictions
y_pred = model.predict(X_test_tfidf)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("=" * 45)

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Ham", "Spam"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

# Save trained model
joblib.dump(model, MODEL_DIR / "spam_model.pkl")
joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")

print("\nSaved Files:")
print("- models/spam_model.pkl")
print("- models/tfidf_vectorizer.pkl")

print("\n" + "=" * 45)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
