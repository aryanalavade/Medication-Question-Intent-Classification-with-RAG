
import chromadb
from sentence_transformers import SentenceTransformer

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Connect to the local database
client = chromadb.PersistentClient(path="chroma_db")

# Access the medication questions collection
collection = client.get_collection("medication_questions")

# Define a new medication question
query = input("Enter a medication question: ")

# Generate an embedding for the new question
query_embedding = model.encode(query).tolist()

# Search for the five most similar questions
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)

# Display the retrieved questions
for i in range(len(results["documents"][0])):
    print(f"\nResult {i + 1}")
    print("Question:", results["documents"][0][i])
    print("Intent:", results["metadatas"][0][i]["intent"])
    print("Distance:", results["distances"][0][i])
