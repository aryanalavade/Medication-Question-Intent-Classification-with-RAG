
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

# Load the datasets
train_df = pd.read_csv("data/processed/retrieval_pool.csv")
test_df = pd.read_csv("data/processed/test_set.csv")

# Find the majority class in the training data
majority_class = train_df["intent"].value_counts().idxmax()

# Predict the majority class for every test question
predictions = [majority_class] * len(test_df)

# Evaluate predictions
accuracy = accuracy_score(test_df["intent"], predictions)

print("Majority class:", majority_class)
print("Test questions:", len(test_df))
print("Test accuracy:", round(accuracy, 4))

print("\nClassification report:")
print(
    classification_report(
        test_df["intent"],
        predictions,
        zero_division=0
    )
)
