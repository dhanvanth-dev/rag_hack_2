import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import httpx
import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from dotenv import load_dotenv

# --- Load environment variables from .env file ---
load_dotenv()

# === CONFIG ===
FAISS_INDEX_PATH = "faiss_index/index.faiss"
CHUNKS_PATH = "faiss_index/chunks.pkl"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# --- RAG Core Logic (Adapted from your provided code) ---

def load_faiss_index(index_path):
    """Loads a FAISS index from the specified path."""
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"FAISS index file not found at {index_path}")
    return faiss.read_index(index_path)

def load_chunks(chunks_path):
    """Loads the text chunks from a pickled file."""
    if not os.path.exists(chunks_path):
        raise FileNotFoundError(f"Chunks file not found at {chunks_path}")
    with open(chunks_path, "rb") as f:
        return pickle.load(f)

def get_embeddings(texts, model):
    """Generates embeddings for a list of texts using the SentenceTransformer model."""
    embeddings = model.encode(texts, batch_size=16, show_progress_bar=False)
    return np.array(embeddings).astype("float32")

def retrieve_top_k(query_embed, index, chunks, k=7):
    """Retrieves the top-k most relevant chunks for a given query embedding."""
    D, I = index.search(np.array([query_embed]).astype("float32"), k)
    return [chunks[i] for i in I[0]]

def format_query(user_question: str, chunks: list) -> str:
    """
    Formats the prompt for the LLM with the retrieved context and question.
    This version is refined to produce a single-line, direct answer without lists.
    """
    context = "\n\n".join(chunks)
    return f"""You are an assistant answering questions based only on the following policy content:
-----
{context}
-----
Question: {user_question}
Answer the question directly and concisely, using only the provided policy content.
Format your response as a single, continuous sentence or paragraph.
If possible, include the relevant clause or section name in your answer.
Do not use bullet points or lists. Do not include any introductory phrases, conversational remarks, or preambles.
Do not include a concluding summary.
"""

async def call_deepseek_r1(prompt: str) -> str:
    """Calls the deepseek model via the OpenRouter API."""
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY not found in environment variables.")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": "deepseek/deepseek-r1-0528:free",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
    }
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=body,
                timeout=20,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"[ERROR] API call failed: {e}")
        return f"Error: {e}"


async def process_queries(questions: list, k=5):
    """Processes a list of questions concurrently using the RAG pipeline."""
    try:
        faiss_index = load_faiss_index(FAISS_INDEX_PATH)
        chunks = load_chunks(CHUNKS_PATH)
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    async def query_llm(question):
        """Processes a single question."""
        query_embed = get_embeddings([question], model)[0]
        top_chunks = retrieve_top_k(query_embed, faiss_index, chunks, k=k)
        prompt = format_query(question, top_chunks)
        answer = await call_deepseek_r1(prompt)
        return answer

    results = await asyncio.gather(*(query_llm(q) for q in questions))
    return results


# --- FastAPI Application ---

class RunRequest(BaseModel):
    documents: str
    questions: list[str]

class RunResponse(BaseModel):
    answers: list[str]

app = FastAPI(
    title="Retrieval System API",
    version="1.0.0",
    description="An API endpoint to run a RAG submission against a policy document.",
    docs_url="/api/v1/docs",
    redoc_url=None
)

@app.post(
    "/hackrx/run",
    response_model=RunResponse,
    tags=["hackrx"],
    summary="Run Submissions",
    description="Processes a list of questions against a policy document and returns a list of answers."
)
async def run_submission(request: RunRequest):
    """
    Handles a POST request to run a RAG submission.
    """
    try:
        answers = await process_queries(request.questions, k=5)
        return {"answers": answers}
    except HTTPException as e:
        raise e
    except Exception as e:
        print(f"[ERROR] An unexpected error occurred: {e}")
        raise HTTPException(status_code=500, detail="An internal server error occurred.")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
