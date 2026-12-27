
import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer


# Load the retrieval dataset
df = pd.read_csv("data/processed/retrieval_pool.csv")

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Connect to the local database
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("medication_questions")


def retrieve_evidence(query, medication):
    # Validate the inputs
    if not medication or not medication.strip():
        return []

    # Find matching medication labels
    matches = df[
        df["Focus (Drug)"].str.contains(
            medication.strip(),
            case=False,
            na=False,
            regex=False
        )
    ]

    # Stop if the medication is not in the dataset
    if matches.empty:
        return []

    # Get the exact medication labels stored in the database
    matching_drugs = matches["Focus (Drug)"].drop_duplicates().tolist()

    # Generate the question embedding
    query_embedding = model.encode(query).tolist()

    # Build a medication-specific filter
    if len(matching_drugs) == 1:
        medication_filter = {
            "focus_drug": matching_drugs[0]
        }
    else:
        medication_filter = {
            "$or": [
                {"focus_drug": drug}
                for drug in matching_drugs
            ]
        }

    # Search the vector database
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(5, len(matches)),
        where=medication_filter,
        include=["documents", "metadatas", "distances"]
    )

    # Store retrieved evidence
    evidence = []

    for i in range(len(results["documents"][0])):
        metadata = results["metadatas"][0][i]

        evidence.append({
            "question": results["documents"][0][i],
            "intent": metadata["intent"],
            "medication": metadata["focus_drug"],
            "answer": metadata["answer"],
            "section": metadata["section_title"],
            "source": metadata["url"],
            "distance": results["distances"][0][i]
        })

    return evidence


# Test the retrieval function
if __name__ == "__main__":
    query = "How does the Breo inhaler work?"
    medication = "Breo"

    evidence = retrieve_evidence(query, medication)

    if not evidence:
        print("No medication-specific evidence found.")

    for item in evidence:
        print("\nQuestion:", item["question"])
        print("Medication:", item["medication"])
        print("Intent:", item["intent"])
        print("Distance:", round(item["distance"], 4))
        print("Answer:", item["answer"])
        print("Source:", item["source"])
