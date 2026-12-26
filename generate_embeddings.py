
import pandas as pd
from sentence_transformers import SentenceTransformer

# Load the retrieval dataset
df = pd.read_csv("data/processed/retrieval_pool.csv")

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Extract medication questions
questions = df["Question"].tolist()

# Generate embeddings
embeddings = model.encode(questions, show_progress_bar=True)

# Display results
print("Number of questions:", len(questions))
print("Embedding dimensions:", embeddings.shape)
print("First question:", questions[0])
print("First embedding shape:", embeddings[0].shape)
