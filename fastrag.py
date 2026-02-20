from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util

try:
    from gemini import Gemini
except ImportError:
    Gemini = None

app = FastAPI()

documents = [
    {"id": 1, "title": "Document 1", "content": "This is the first document."},
    {"id": 2, "title": "Document 2", "content": "This is the second document."},
]

model = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = {
    doc["id"]: model.encode(doc["content"], convert_to_tensor=True) for doc in documents
}

gemini_client = Gemini() if Gemini is not None else None

class QueryRequest(BaseModel):
    query: str


@app.post("/query")
def query_rag(request: QueryRequest):
    query_embedding = model.encode(request.query, convert_to_tensor=True)
    best_doc = None
    best_score = float("-inf")

    for doc in documents:
        score = util.cos_sim(query_embedding, doc_embeddings[doc["id"]]).item()
        if score > best_score:
            best_score = score
            best_doc = doc

    if best_doc is None:
        raise HTTPException(status_code=404, detail="No documents available")

    prompt = (
        "Use the following document to answer the question: "
        f"{best_doc['content']}\nQuestion: {request.query}\nAnswer:"
    )

    try:
        if gemini_client is None:
            raise RuntimeError("Gemini client is not available")

        response = gemini_client.generate_content(prompt)
        answer = response.text if hasattr(response, "text") else str(response)
        return {"document": best_doc["content"], "answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))