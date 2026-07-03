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
    path="/chroma_db"
)

collection = client.get_collection(
    name="pdf_collection"
)

# -----------------------------
# RAG FUNCTION
# -----------------------------

def ask_question(query, history):

    # -----------------------------
    # QUERY EMBEDDING
    # -----------------------------

    query_embedding = embedding_model.encode(
        query
    )

    # -----------------------------
    # SEMANTIC SEARCH
    # -----------------------------

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=3
    )

    # -----------------------------
    # HALLUCINATION CONTROL
    # -----------------------------

    best_distance = (
        results["distances"][0][0]
    )

    if best_distance > 1.0:

        return (
            "I could not find relevant "
            "information in the document."
        )

    # -----------------------------
    # SOURCE
    # -----------------------------

    source = (
        results["metadatas"][0][0]["source"]
    )

    # -----------------------------
    # CONTEXT
    # -----------------------------

    context = "\n\n".join(
        results["documents"][0]
    )

    # -----------------------------
    # CONVERSATION HISTORY
    # -----------------------------

    conversation = ""

    for msg in history:

        role = msg["role"]
        content = msg["content"]

        conversation += (
            f"{role}: {content}\n"
        )

    # -----------------------------
    # PROMPT
    # -----------------------------

    prompt = f"""
You are a helpful AI assistant.

Use:
1. Conversation history
2. Retrieved context

to answer the question.

STRICT RULES:
- Answer ONLY from the provided context.
- Do NOT use outside knowledge.
You are a senior Python developer.

Use ONLY the retrieved code.

Explain what the code does.

If the retrieved code contains logic related
to the question, explain it.

Only say:
"I could not find the answer in the codebase."

when the retrieved code is completely unrelated.

Conversation History:
{conversation}

Context:
{context}

Question:
{query}
"""

    # -----------------------------
    # LLM STREAM RESPONSE
    # -----------------------------

    stream = ollama.chat(
        model="phi3:mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        stream=True
    )

    # -----------------------------
    # BUILD RESPONSE
    # -----------------------------

    full_response = ""

    for chunk in stream:

        content = (
            chunk["message"]["content"]
        )

        full_response += content

    # -----------------------------
    # FINAL ANSWER
    # -----------------------------

    final_answer = (
        full_response
        +
        f"\n\nSource: {source}"
    )

    return final_answer