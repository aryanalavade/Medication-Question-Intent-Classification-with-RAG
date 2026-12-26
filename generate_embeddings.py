
from sentence_transformers import SentenceTransformer, util

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Define example questions
questions = [
    "Can I take ibuprofen with aspirin?",
    "Does aspirin interact with ibuprofen?",
    "What dosage of ibuprofen should I take?"
]

# Generate embeddings
embeddings = model.encode(questions, convert_to_tensor=True)

# Calculate cosine similarity
similarity_scores = util.cos_sim(embeddings, embeddings)

# Display similarity scores
for i in range(len(questions)):
    for j in range(i + 1, len(questions)):
        print(f"\nQuestion 1: {questions[i]}")
        print(f"Question 2: {questions[j]}")
        print(f"Cosine similarity: {similarity_scores[i][j].item():.4f}")
