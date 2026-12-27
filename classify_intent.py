
import chromadb
from sentence_transformers import SentenceTransformer
from collections import Counter, defaultdict

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Connect to the ChromaDB database
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("medication_questions")

# Define a new medication question
query = input("Enter a medication question: ")

# Generate the question embedding
query_embedding = model.encode(query).tolist()

# Retrieve the nine most similar questions
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=9
)

# Extract the retrieved intent labels and distances
intents = [
    metadata["intent"]
    for metadata in results["metadatas"][0]
]

distances = results["distances"][0]

# Count the retrieved intent labels
intent_counts = Counter(intents)

# Calculate inverse-distance-weighted scores
intent_weights = defaultdict(float)

for intent, distance in zip(intents, distances):
    weight = 1 / (distance + 1e-6)
    intent_weights[intent] += weight

# Predict the intent with the highest weighted score
predicted_intent = max(
    intent_weights,
    key=intent_weights.get
)

# Display the classification results
print("\nRetrieved intents:", intents)
print("Intent counts:", dict(intent_counts))
print("Weighted intent scores:")

for intent, score in sorted(
    intent_weights.items(),
    key=lambda item: item[1],
    reverse=True
):
    print(f"{intent}: {score:.4f}")

print("\nPredicted intent:", predicted_intent)
