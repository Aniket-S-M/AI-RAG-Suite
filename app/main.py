from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from rag import ask_question

app = FastAPI()

# -----------------------------
# REQUEST MODEL
# -----------------------------

class QueryRequest(BaseModel):
    question: str
    history: List[dict]

# -----------------------------
# CHAT ENDPOINT
# -----------------------------

@app.post("/chat")
def chat(request: QueryRequest):

    answer = ask_question(
        request.question,
        request.history
    )

    return {
        "answer": answer
    }