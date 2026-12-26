
import chromadb
from sentence_transformers import SentenceTransformer
from collections import Counter

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Connect to the ChromaDB database
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("medication_questions")

# Define a new medication question
query = input("Enter a medication question: ")

# Generate the question embedding
query_embedding = model.encode(query).tolist()

# Retrieve the five most similar questions
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)

# Extract the retrieved intent labels
intents = [
    metadata["intent"]
    for metadata in results["metadatas"][0]
]

# Predict the most common intent
intent_counts = Counter(intents)
predicted_intent = intent_counts.most_common(1)[0][0]

# Display the classification results
print("\nRetrieved intents:", intents)
print("Intent counts:", dict(intent_counts))
print("Predicted intent:", predicted_intent)
