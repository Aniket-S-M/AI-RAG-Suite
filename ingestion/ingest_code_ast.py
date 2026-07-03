import os
import ast
import chromadb

from sentence_transformers import (
    SentenceTransformer
)

# -----------------------------
# GET PROJECT PATH
# -----------------------------

project_path = input(
    "Enter project path: "
).strip().strip('"')

if not os.path.exists(project_path):

    print("Path does not exist!")
    exit()

# -----------------------------
# FIND PYTHON FILES
# -----------------------------

code_files = []

for root, dirs, files in os.walk(
    project_path
):

    dirs[:] = [
        d for d in dirs
        if d not in [
            "venv",
            ".venv",
            "env",
            "__pycache__",
            ".git",
            "site-packages"
        ]
    ]

    for file in files:

        if file.endswith(".py"):

            code_files.append(
                os.path.join(
                    root,
                    file
                )
            )

print(
    f"\nFound {len(code_files)} Python files"
)

# -----------------------------
# STORAGE
# -----------------------------

all_chunks = []
all_metadatas = []
all_ids = []

chunk_id = 0

# -----------------------------
# AST EXTRACTION
# -----------------------------

for file_path in code_files:

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as f:

            code = f.read()

        tree = ast.parse(code)

        lines = code.splitlines()

        for node in ast.walk(tree):

            # ---------------------
            # FUNCTIONS
            # ---------------------

            if isinstance(
                node,
                ast.FunctionDef
            ):

                start = node.lineno
                end = node.end_lineno

                function_code = "\n".join(
                    lines[start - 1:end]
                )

                all_chunks.append(
                    function_code
                )

                all_metadatas.append(
                    {
                        "source": file_path,
                        "type": "function",
                        "name": node.name
                    }
                )

                all_ids.append(
                    str(chunk_id)
                )

                chunk_id += 1

            # ---------------------
            # CLASSES
            # ---------------------

            elif isinstance(
                node,
                ast.ClassDef
            ):

                start = node.lineno
                end = node.end_lineno

                class_code = "\n".join(
                    lines[start - 1:end]
                )

                all_chunks.append(
                    class_code
                )

                all_metadatas.append(
                    {
                        "source": file_path,
                        "type": "class",
                        "name": node.name
                    }
                )

                all_ids.append(
                    str(chunk_id)
                )

                chunk_id += 1

    except Exception as e:

        print(
            f"Error in {file_path}"
        )

        print(e)

# -----------------------------
# SUMMARY
# -----------------------------

print(
    f"\nAST Chunks Created: "
    f"{len(all_chunks)}"
)

# -----------------------------
# EMBEDDINGS
# -----------------------------

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

embeddings = embedding_model.encode(
    all_chunks
)

print(
    f"Embeddings Created: "
    f"{len(embeddings)}"
)

# -----------------------------
# CHROMADB
# -----------------------------

client = chromadb.PersistentClient(
    path="chroma_db"
)

try:

    client.delete_collection(
        "ast_code_collection"
    )

except:
    pass

collection = client.get_or_create_collection(
    name="ast_code_collection"
)

collection.add(
    documents=all_chunks,
    embeddings=embeddings.tolist(),
    metadatas=all_metadatas,
    ids=all_ids
)

print(
    "\nAST Codebase Stored!"
)