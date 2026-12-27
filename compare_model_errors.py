
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from collections import Counter, defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Load the datasets
train_df = pd.read_csv("data/processed/retrieval_pool.csv")
test_df = pd.read_csv("data/processed/test_set.csv")

X_train = train_df["Question"]
y_train = train_df["intent"]

X_test = test_df["Question"]
y_test = test_df["intent"]

# Train the TF-IDF classifier
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

classifier = LogisticRegression(max_iter=1000)
classifier.fit(X_train_tfidf, y_train)

tfidf_predictions = classifier.predict(X_test_tfidf)

# Load the sentence embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("medication_questions")

# Generate test embeddings
embeddings = model.encode(X_test.tolist()).tolist()

# Retrieve nine nearest training questions
results = collection.query(
    query_embeddings=embeddings,
    n_results=9
)

# Predict using distance-weighted KNN
knn_predictions = []
all_weighted_scores = []

for metadata_list, distance_list in zip(
    results["metadatas"],
    results["distances"]
):
    intents = [
        metadata["intent"]
        for metadata in metadata_list
    ]

    # Calculate inverse-distance-weighted scores
    intent_weights = defaultdict(float)

    for intent, distance in zip(intents, distance_list):
        weight = 1 / (distance + 1e-6)
        intent_weights[intent] += weight

    # Predict the intent with the highest weighted score
    prediction = max(
        intent_weights,
        key=intent_weights.get
    )

    knn_predictions.append(prediction)
    all_weighted_scores.append(dict(intent_weights))

# Compare model predictions
comparison = pd.DataFrame({
    "Question": X_test,
    "Actual": y_test,
    "TFIDF_Prediction": tfidf_predictions,
    "KNN_Prediction": knn_predictions,
    "Weighted_Scores": all_weighted_scores
})

comparison["TFIDF_Correct"] = (
    comparison["Actual"] == comparison["TFIDF_Prediction"]
)

comparison["KNN_Correct"] = (
    comparison["Actual"] == comparison["KNN_Prediction"]
)


# Evaluate both classifiers
print("\nClassification performance")
print("-" * 50)

for name, predictions in [
    ("TF-IDF", tfidf_predictions),
    ("Weighted KNN", knn_predictions)
]:
    print(f"\n{name}")
    print("Accuracy:", round(
        accuracy_score(y_test, predictions), 4
    ))
    print("Macro F1:", round(
        f1_score(y_test, predictions, average="macro"), 4
    ))

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

# Summarize model agreement
print("\nModel comparison")
print("-" * 50)

print(
    "Both correct:",
    (
        comparison["TFIDF_Correct"]
        & comparison["KNN_Correct"]
    ).sum()
)

print(
    "Both incorrect:",
    (
        ~comparison["TFIDF_Correct"]
        & ~comparison["KNN_Correct"]
    ).sum()
)

print(
    "Only TF-IDF correct:",
    (
        comparison["TFIDF_Correct"]
        & ~comparison["KNN_Correct"]
    ).sum()
)

print(
    "Only KNN correct:",
    (
        ~comparison["TFIDF_Correct"]
        & comparison["KNN_Correct"]
    ).sum()
)

# Display questions where models disagree
print("\nModel disagreements")
print("-" * 50)

disagreements = comparison[
    comparison["TFIDF_Prediction"]
    != comparison["KNN_Prediction"]
]

for _, row in disagreements.iterrows():
    print("\nQuestion:", row["Question"])
    print("Actual:", row["Actual"])
    print("TF-IDF:", row["TFIDF_Prediction"])
    print("Weighted KNN:", row["KNN_Prediction"])
    print("Weighted scores:", row["Weighted_Scores"])
