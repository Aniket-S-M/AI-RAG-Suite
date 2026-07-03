from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
import fitz
import re 
from langchain_text_splitters import RecursiveCharacterTextSplitter
# -----------------------------
# STEP 1: READ PDF
# -----------------------------

def clean_text(text):

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)

    # Remove weird repeated symbols
    text = re.sub(r'[`~,|]+', ' ', text)

    # Remove multiple dashes
    text = re.sub(r'-{2,}', ' ', text)

    # Remove strange unicode artifacts
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)

    # Remove isolated page numbers
    text = re.sub(r'\b\d+\b', ' ', text)

    # Remove repeated spaces again
    text = re.sub(r'\s+', ' ', text)

    return text.strip()

doc = fitz.open("data/sample.pdf")

text = ""


for page in doc:
    text += page.get_text()

print("PDF loaded successfully!")

# -----------------------------
# STEP 2: CHUNK TEXT
# -----------------------------
text = clean_text(text)



splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=400
)

chunks = splitter.split_text(text)

print(f"Total chunks created: {len(chunks)}")

# -----------------------------
# STEP 3: LOAD EMBEDDING MODEL
# -----------------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# -----------------------------
# STEP 4: CREATE EMBEDDINGS
# -----------------------------

embeddings = model.encode(chunks)

print("Embeddings created!")

# -----------------------------
# STEP 5: STORE IN CHROMADB
# -----------------------------

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_or_create_collection(
    name="pdf_collection"
)

collection.add(
    documents=chunks,
    embeddings=embeddings.tolist(),
    metadatas=[
        {"source": "sample.pdf"}
        for _ in chunks
    ],
    ids=[str(i) for i in range(len(chunks))]
)

print("Data stored in ChromaDB!")