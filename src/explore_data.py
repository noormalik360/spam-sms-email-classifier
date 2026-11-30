
import pandas as pd
from pathlib import Path

# Project directory
project_folder = Path(__file__).resolve().parent.parent

# Dataset file path
file_path = project_folder / "dataset" / "SMSSpamCollection.tsv"

print("SPAM SMS CLASSIFIER")
print("=" * 40)

# Check dataset file
if not file_path.exists():
    print("ERROR: Dataset file not found!")
else:
    # Load dataset
    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=["label", "message"]
    )

    # Display first five messages
    print("\nFIRST FIVE MESSAGES:")
    print(df.head().to_string(index=False))

    # Dataset size
    print("\nDATASET SHAPE:")
    print(df.shape)

    # Count messages
    print("\nMESSAGE DISTRIBUTION:")
    print(df["label"].value_counts())

    # Check missing values
    print("\nMISSING VALUES:")
    print(df.isnull().sum())

    print("\nDataset loaded successfully!")
