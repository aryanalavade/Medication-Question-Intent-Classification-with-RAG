
import pandas as pd

# Load the retrieval dataset
df = pd.read_csv("data/processed/retrieval_pool.csv")

# Normalize questions
df["question_key"] = (
    df["Question"]
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

# Find questions appearing more than once
duplicates = df[df.duplicated("question_key", keep=False)]

# Display duplicates with their labels
print("Duplicate questions:", len(duplicates))

if len(duplicates) > 0:
    duplicates = duplicates.sort_values("question_key")

    for question, group in duplicates.groupby("question_key"):
        labels = group["intent"].unique()

        print("\nQuestion:", question)
        print("Intents:", labels)
