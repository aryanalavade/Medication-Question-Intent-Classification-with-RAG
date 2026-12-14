from sklearn.model_selection import train_test_split
from pathlib import Path

import pandas as pd

dataset_path = (
    Path(__file__).resolve().parent
    / "data/raw/Medication_QA_MedInfo2019-master/MedInfo2019-QA-Medications.xlsx"
)

with pd.ExcelFile(dataset_path) as workbook:
    for sheet_name in workbook.sheet_names:
        preview = workbook.parse(sheet_name, nrows=3)
        print(f"\nSheet: {sheet_name}")
        print("Columns:", preview.columns.tolist())
        
df = pd.read_excel(
    dataset_path,
    sheet_name="DrugQA",
    usecols=["Question", "Question Type"],
)

questions = df["Question"].astype("string").str.strip().replace("", pd.NA)
labels = df["Question Type"].astype("string").str.strip().replace("", pd.NA)
usable = questions.notna() & labels.notna()

print(f"\nTotal rows: {len(df)}")
print(f"Missing questions: {questions.isna().sum()}")
print(f"Missing question types: {labels.isna().sum()}")
print(f"Rows with both fields: {usable.sum()}")

print("\nQuestion type counts:")
for label, count in labels[usable].value_counts().items():
    print(f"{label!r}: {count}")

# inspect examples and check for duplicates
selected_types = ["Dose", "Usage", "Side effects", "Interaction"]

selected = pd.DataFrame({"question": questions, "intent": labels})
selected = selected.loc[usable & labels.isin(selected_types)].copy()

for intent in selected_types:
    examples = selected.loc[selected["intent"].eq(intent), "question"]
    print(f"\n{intent} ({len(examples)} rows)")
    for question in examples.sample(n=3, random_state=42):
        print(f"- {question}")

question_key = (
    selected["question"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
)

print(f"\nRepeated question rows beyond the first: {question_key.duplicated().sum()}")
label_counts = selected.groupby(question_key)["intent"].nunique()
print(f"Repeated questions with conflicting labels: {label_counts.gt(1).sum()}")

# add a comparison key and remove the duplicates
unique_questions = (
    selected.assign(question_key=question_key)
    .drop_duplicates(subset="question_key")
)

# split the unique questions
retrieval_pool, test_set = train_test_split(
    unique_questions,
    test_size=0.20,
    random_state=42,
    stratify=unique_questions["intent"],
)

# check for overlap
overlap = set(retrieval_pool["question_key"]) & set(test_set["question_key"])
assert not overlap, "A question appears in both sets."

# print resultsprint(f"\nRetrieval pool: {len(retrieval_pool)}")
print(retrieval_pool["intent"].value_counts().to_string())

print(f"\nHeld-out test set: {len(test_set)}")
print(test_set["intent"].value_counts().to_string())

print(f"\nOverlapping questions: {len(overlap)}")