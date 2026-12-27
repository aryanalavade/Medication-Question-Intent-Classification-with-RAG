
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

# Get the medication question
query = input("Enter a medication question: ").strip()
medication = input("Enter the medication name: ").strip()

# Find matching medication labels
matches = df[
    df["Focus (Drug)"].str.contains(
        medication,
        case=False,
        na=False,
        regex=False
    )
]

if matches.empty:
    print(f"\nNo records found for {medication}.")
    print("Medication-specific evidence is unavailable.")
    print("No answer will be generated from unrelated medications.")

else:
    # Get the exact medication labels stored in the database
    matching_drugs = matches["Focus (Drug)"].drop_duplicates().tolist()

    print(f"\nFound {len(matches)} matching medication records.")
    print("Matching medication labels:", matching_drugs)

    # Generate the question embedding
    query_embedding = model.encode(query).tolist()

    
    # Build a filter for matching medication labels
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


    # Search only matching medication records
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(5, len(matches)),
        where=medication_filter,
        include=["documents", "metadatas", "distances"]
    )

    # Display retrieved evidence
    for i in range(len(results["documents"][0])):
        metadata = results["metadatas"][0][i]

        print(f"\n{'=' * 60}")
        print(f"Result {i + 1}")
        print("Retrieved Question:", results["documents"][0][i])
        print("Intent:", metadata["intent"])
        print("Medication:", metadata["focus_drug"])
        print("Distance:", round(results["distances"][0][i], 4))
        print("\nAnswer:")
        print(metadata["answer"])
        print("\nSection:", metadata["section_title"])
        print("Source:", metadata["url"])
        print("=" * 60)
