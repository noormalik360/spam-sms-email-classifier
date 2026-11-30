
import joblib
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load trained model and vectorizer
model = joblib.load(MODEL_DIR / "spam_model.pkl")
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")


def predict_message(message):

    # Convert message into numerical features
    message_vector = vectorizer.transform([message])

    # Predict message category
    prediction = model.predict(message_vector)[0]

    # Get prediction probability
    probabilities = model.predict_proba(message_vector)[0]

    if prediction == 1:
        result = "SPAM"
        confidence = probabilities[1] * 100
    else:
        result = "HAM (LEGITIMATE MESSAGE)"
        confidence = probabilities[0] * 100

    return result, confidence


# Main program
print("=" * 45)
print("       SPAM SMS / EMAIL CLASSIFIER")
print("=" * 45)

while True:

    message = input("\nEnter a message (or type 'exit' to quit): ")

    if message.lower().strip() == "exit":
        print("\nThank you for using Spam Classifier!")
        break

    if not message.strip():
        print("Please enter a valid message.")
        continue

    result, confidence = predict_message(message)

    print("\nPREDICTION:", result)
    print(f"CONFIDENCE: {confidence:.2f}%")
    print("-" * 45)
