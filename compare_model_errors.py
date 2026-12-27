
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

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

# Predict KNN intents
knn_predictions = []

for metadata_list in results["metadatas"]:
    intents = [metadata["intent"] for metadata in metadata_list]
    prediction = Counter(intents).most_common(1)[0][0]
    knn_predictions.append(prediction)

# Compare model predictions
comparison = pd.DataFrame({
    "Question": X_test,
    "Actual": y_test,
    "TFIDF_Prediction": tfidf_predictions,
    "KNN_Prediction": knn_predictions
})

comparison["TFIDF_Correct"] = (
    comparison["Actual"] == comparison["TFIDF_Prediction"]
)

comparison["KNN_Correct"] = (
    comparison["Actual"] == comparison["KNN_Prediction"]
)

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
    print("KNN:", row["KNN_Prediction"])
