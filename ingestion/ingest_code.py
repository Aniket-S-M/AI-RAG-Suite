import os

import chromadb

from sentence_transformers import (
    SentenceTransformer
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

# -----------------------------
# GET PROJECT PATH
# -----------------------------

project_path = input(
    "Enter project path: "
).strip().strip('"')

# -----------------------------
# VALIDATE PATH
# -----------------------------

if not os.path.exists(project_path):

    print("Path does not exist!")
    exit()

# -----------------------------
# FIND PYTHON FILES
# -----------------------------

code_files = []

all_chunks = []
all_metadatas = []
all_ids = []

chunk_id = 0

for root, dirs, files in os.walk(
    project_path
):

    dirs[:] = [
        d for d in dirs
        if d not in [
            "venv",
            "env",
            ".env",
            ".venv",
            "fast-env",
            "__pycache__",
            ".git",
            "site-packages"
        ]
    ]

    for file in files:

        if file.endswith(".py"):

            full_path = os.path.join(
                root,
                file
            )

            code_files.append(
                full_path
            )

print(
    f"\nFound {len(code_files)} Python files"
)

# -----------------------------
# CHUNKER
# -----------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# -----------------------------
# READ + CHUNK FILES
# -----------------------------

for file_path in code_files:

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as f:

            code = f.read()

        chunks = splitter.split_text(
            code
        )

        for chunk in chunks:

            all_chunks.append(
                chunk
            )

            all_metadatas.append(
                {
                    "source": file_path
                }
            )

            all_ids.append(
                str(chunk_id)
            )

            chunk_id += 1

    except Exception as e:

        print(
            f"Error reading {file_path}"
        )

        print(e)

# -----------------------------
# SUMMARY
# -----------------------------

print(
    f"\nTotal Chunks: {len(all_chunks)}"
)

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# -----------------------------
# CREATE EMBEDDINGS
# -----------------------------

embeddings = embedding_model.encode(
    all_chunks
)

print(
    f"Embeddings Created: "
    f"{len(embeddings)}"
)

# -----------------------------
# CONNECT TO CHROMADB
# -----------------------------

client = chromadb.PersistentClient(
    path="chroma_db"
)

# -----------------------------
# DELETE OLD COLLECTION
# -----------------------------

try:

    client.delete_collection(
        "code_collection"
    )

except:

    pass

# -----------------------------
# CREATE COLLECTION
# -----------------------------

collection = client.get_or_create_collection(
    name="code_collection"
)

# -----------------------------
# STORE DATA
# -----------------------------

collection.add(
    documents=all_chunks,
    embeddings=embeddings.tolist(),
    metadatas=all_metadatas,
    ids=all_ids
)

print(
    "\nCodebase stored in ChromaDB!"
)
print("\nCollections:")

for c in client.list_collections():
    print(c.name)

print("\nDatabase Path:")
print("chroma_db")