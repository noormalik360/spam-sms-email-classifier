
import pandas as pd
import re
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset paths
input_file = BASE_DIR / "dataset" / "SMSSpamCollection.tsv"
output_file = BASE_DIR / "dataset" / "processed_sms.csv"

print("TEXT PREPROCESSING")
print("=" * 40)

# Load original dataset
df = pd.read_csv(
    input_file,
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Text cleaning function
def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove special characters and punctuation
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Apply text cleaning
df["cleaned_message"] = df["message"].apply(clean_text)

# Convert labels into numbers
df["label_encoded"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Save processed dataset
df.to_csv(output_file, index=False)

# Display results
print("\nOriginal Messages:")
print(df["message"].head())

print("\nCleaned Messages:")
print(df["cleaned_message"].head())

print("\nLabel Encoding:")
print(df[["label", "label_encoded"]].head())

print("\nProcessed Dataset Shape:")
print(df.shape)

print("\nPreprocessing completed successfully!")
print(f"Saved file: {output_file}")
