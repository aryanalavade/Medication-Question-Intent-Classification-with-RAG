
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from collections import Counter
from sklearn.metrics import accuracy_score, classification_report

# Load the held-out test dataset
test_df = pd.read_csv("data/processed/test_set.csv")

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("medication_questions")

# Generate embeddings for test questions
questions = test_df["Question"].tolist()
embeddings = model.encode(questions).tolist()

# Retrieve the nine nearest training questions
results = collection.query(
    query_embeddings=embeddings,
    n_results=9
)

# Predict intents using majority voting
predictions = []

for metadata_list in results["metadatas"]:
    intents = [metadata["intent"] for metadata in metadata_list]
    predicted_intent = Counter(intents).most_common(1)[0][0]
    predictions.append(predicted_intent)

# Evaluate predictions
y_test = test_df["intent"]

print("Number of neighbors:", 9)
print("Test questions:", len(test_df))
print("Test accuracy:", round(accuracy_score(y_test, predictions), 4))

print("\nClassification report:")
print(classification_report(y_test, predictions, zero_division=0))
