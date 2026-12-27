
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

# Load the retrieval dataset
df = pd.read_csv("data/processed/retrieval_pool.csv")

# Handle missing source metadata
df["Section Title"] = df["Section Title"].fillna("")
df["URL"] = df["URL"].fillna("")
df["Focus (Drug)"] = df["Focus (Drug)"].fillna("").astype(str)

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Generate question embeddings
questions = df["Question"].tolist()
embeddings = model.encode(questions).tolist()

# Create a local ChromaDB database
client = chromadb.PersistentClient(path="chroma_db")

# Create or access the collection
collection = client.get_or_create_collection(
    name="medication_questions",
    metadata={"hnsw:space": "cosine"}
)

# Store questions, embeddings, and medication information
collection.upsert(
    ids=[str(i) for i in range(len(df))],
    documents=questions,
    embeddings=embeddings,
    metadatas=[
        {
            "intent": str(row["intent"]),
            "focus_drug": str(row["Focus (Drug)"]),
            "answer": str(row["Answer"]),
            "section_title": str(row["Section Title"]),
            "url": str(row["URL"])
        }
        for _, row in df.iterrows()
    ]
)

# Display database information
print("Number of stored questions:", collection.count())
print("Collection name:", collection.name)

# Verify a stored record
sample = collection.get(
    ids=["0"],
    include=["documents", "metadatas"]
)

print("\nSample stored question:", sample["documents"][0])
print("\nSample stored metadata:", sample["metadatas"][0])
