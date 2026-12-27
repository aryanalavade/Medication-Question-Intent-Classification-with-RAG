
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# Load the dataset
project_dir = Path(__file__).resolve().parent

file_path = (
    project_dir
    / "data/raw/Medication_QA_MedInfo2019-master/MedInfo2019-QA-Medications.xlsx"
)

excel_file = pd.ExcelFile(file_path)

print("Available sheets:", excel_file.sheet_names)

df = pd.read_excel(file_path, sheet_name="DrugQA")

print("\nDataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())


# Clean and select relevant columns


selected = df[
    [
        "Question",
        "Focus (Drug)",
        "Question Type",
        "Answer",
        "Section Title",
        "URL"
    ]
].copy()



selected = selected.dropna(subset=["Question", "Question Type"])

selected["Question"] = selected["Question"].astype(str).str.strip()
selected["intent"] = selected["Question Type"].astype(str).str.strip()

selected = selected[
    (selected["Question"] != "")
    & (selected["intent"] != "")
].copy()


# Filter to the four intent classes
intents = ["Dose", "Usage", "Side effects", "Interaction"]

selected = selected[selected["intent"].isin(intents)].copy()

print("\nSelected dataset shape:", selected.shape)
print("\nIntent distribution:")
print(selected["intent"].value_counts())


# View example questions
for intent in intents:
    print(f"\n--- {intent} examples ---")
    print(
        selected.loc[selected["intent"] == intent, "Question"]
        .sample(min(3, (selected["intent"] == intent).sum()), random_state=42)
        .to_string(index=False)
    )


# Check for duplicate questions
question_key = (
    selected["Question"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

label_counts = selected.groupby(question_key)["intent"].nunique()

assert not label_counts.gt(1).any(), (
    "Duplicate questions have conflicting intent labels."
)

print("\nDuplicate question rows:", question_key.duplicated().sum())

unique_questions = (
    selected.assign(question_key=question_key)
    .drop_duplicates(subset="question_key")
    .drop(columns="question_key")
    .reset_index(drop=True)
)

print("Dataset shape after deduplication:", unique_questions.shape)


# Split into retrieval pool and test set
retrieval_pool, test_set = train_test_split(
    unique_questions,
    test_size=0.20,
    random_state=42,
    stratify=unique_questions["intent"]
)

retrieval_keys = (
    retrieval_pool["Question"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

test_keys = (
    test_set["Question"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

assert set(retrieval_keys).isdisjoint(set(test_keys)), (
    "Question overlap detected between retrieval pool and test set."
)


# Print split results
print(f"\nRetrieval pool: {len(retrieval_pool)}")
print(f"Held-out test set: {len(test_set)}")

print("\nRetrieval pool intent distribution:")
print(retrieval_pool["intent"].value_counts())

print("\nTest set intent distribution:")
print(test_set["intent"].value_counts())


# Save processed datasets
processed_dir = project_dir / "data/processed"
processed_dir.mkdir(parents=True, exist_ok=True)

retrieval_pool.to_csv(processed_dir / "retrieval_pool.csv", index=False)
test_set.to_csv(processed_dir / "test_set.csv", index=False)

print("\nProcessed datasets saved successfully.")
print("Output directory:", processed_dir)
