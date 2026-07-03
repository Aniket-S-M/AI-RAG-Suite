from sentence_transformers import SentenceTransformer
import chromadb
import ollama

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
    path="chroma_db"
)

collection = client.get_collection(
    name="code_collection"
)

# -----------------------------
# CHAT LOOP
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
    # RETRIEVE CODE
    # -----------------------------

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=3
    )

    # -----------------------------
    # CONTEXT
    # -----------------------------

    context = "\n\n".join(
        results["documents"][0]
    )

    # -----------------------------
    # SOURCES
    # -----------------------------

    sources = []

    for meta in results["metadatas"][0]:

        sources.append(
            meta["source"]
        )

    # -----------------------------
    # DISTANCE CHECK
    # -----------------------------

    best_distance = (
        results["distances"][0][0]
    )

    print(
        f"\nBest Distance: {best_distance}"
    )

    # -----------------------------
    # DEBUG CONTEXT
    # -----------------------------

    print("\nRetrieved Context:\n")
    print(context)

    # -----------------------------
    # PROMPT
    # -----------------------------

    prompt = f"""
You are a senior Python software engineer.

Use ONLY the retrieved code.

Tasks:
1. Explain what the code does.
2. Answer the user's question.
3. Mention important logic.
4. Keep the answer concise.

If the retrieved code is completely unrelated
to the question, say:

"I could not find the answer in the codebase."

Retrieved Code:

{context}

Question:

{query}
"""

    # -----------------------------
    # OLLAMA
    # -----------------------------

    response = ollama.chat(
        model="phi3:mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    # -----------------------------
    # ANSWER
    # -----------------------------

    answer = (
        response["message"]["content"]
    )

    # -----------------------------
    # ADD SOURCES
    # -----------------------------

    answer += "\n\nSources:\n"

    for source in set(sources):

        answer += (
            f"- {source}\n"
        )

    # -----------------------------
    # DISPLAY
    # -----------------------------

    print("\n")
    print(answer)