from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

sentences = [
    "I love programming",
    "Coding is amazing",
    "I enjoy football"
]

embeddings = model.encode(sentences)

print(embeddings.shape)

print(embeddings)