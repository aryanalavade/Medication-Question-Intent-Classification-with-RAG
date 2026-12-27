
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
    n_results=5,
    include=["documents", "metadatas", "distances"]
)

# Display the retrieved evidence
for i in range(len(results["documents"][0])):
    metadata = results["metadatas"][0][i]

    print(f"\n{'=' * 60}")
    print(f"Result {i + 1}")
    print("Retrieved Question:", results["documents"][0][i])
    print("Intent:", metadata["intent"])
    print("Distance:", round(results["distances"][0][i], 4))
    print("\nAnswer:")
    print(metadata["answer"])
    print("\nSection:", metadata["section_title"])
    print("Source:", metadata["url"])
    print("=" * 60)
