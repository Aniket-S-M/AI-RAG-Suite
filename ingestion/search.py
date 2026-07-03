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
    path="../chroma_db"
)

collection = client.get_collection(
    name="pdf_collection"
)

# -----------------------------
# CHAT LOOP
# -----------------------------

while True:

    query = input("\nAsk a question: ")

    if query.lower() == "exit":
        break

    # -----------------------------
    # CREATE QUERY EMBEDDING
    # -----------------------------

    query_embedding = embedding_model.encode(query)

    # -----------------------------
    # SEMANTIC SEARCH
    # -----------------------------

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=3
    )

    # -----------------------------
    # RETRIEVED CONTEXT
    # -----------------------------

    context = "\n\n".join(
        results["documents"][0]
    )

    # -----------------------------
    # PROMPT
    # -----------------------------

    prompt = f"""
You are a helpful AI assistant.

Answer the question using ONLY
the provided context.

If answer is not present,
say:
"I could not find the answer in the document."

Context:
{context}

Question:
{query}
"""

    # -----------------------------
    # GENERATE RESPONSE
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
    # PRINT ANSWER
    # -----------------------------

    print("\nAnswer:\n")

    print(
        response["message"]["content"]
    )