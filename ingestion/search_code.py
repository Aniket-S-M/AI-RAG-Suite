from sentence_transformers import SentenceTransformer
import chromadb

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# -----------------------------
# CONNECT TO CHROMADB
# -----------------------------

client = chromadb.PersistentClient(
    path="../chroma_db"
)

collection = client.get_collection(
    name="code_collection"
)

# -----------------------------
# SEARCH LOOP
# -----------------------------

while True:

    query = input(
        "\nAsk about the codebase: "
    )

    if query.lower() == "exit":
        break

    # -----------------------------
    # QUERY EMBEDDING
    # -----------------------------

    query_embedding = embedding_model.encode(
        query
    )

    # -----------------------------
    # SEARCH
    # -----------------------------

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=3
    )

    # -----------------------------
    # DISPLAY RESULTS
    # -----------------------------

    print("\nTop Matches:\n")

    for i, doc in enumerate(
        results["documents"][0]
    ):

        source = (
            results["metadatas"][0][i]["source"]
        )

        print("=" * 80)
        print(f"Source: {source}")
        print("=" * 80)

        print(doc[:800])

        print("\n")