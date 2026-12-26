
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

# Load the retrieval dataset
df = pd.read_csv("data/processed/retrieval_pool.csv")

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Generate question embeddings
questions = df["Question"].tolist()
embeddings = model.encode(questions).tolist()

# Create a local ChromaDB database
client = chromadb.PersistentClient(path="chroma_db")

# Create a collection
collection = client.get_or_create_collection(
    name="medication_questions",
    metadata={"hnsw:space": "cosine"}
)

# Store questions, embeddings, and intent labels
collection.add(
    ids=[str(i) for i in range(len(df))],
    documents=questions,
    embeddings=embeddings,
    metadatas=[
        {"intent": intent}
        for intent in df["intent"]
    ]
)

# Display database information
print("Number of stored questions:", collection.count())
print("Collection name:", collection.name)
