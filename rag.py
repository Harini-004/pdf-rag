"""RAG core: PDF -> chunks -> embeddings -> retrieve -> answer."""
import os
import numpy as np
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

LLM = "openai/gpt-oss-20b"
embedder = SentenceTransformer("all-MiniLM-L6-v2")


def load_chunks(pdf, size=800, overlap=150):
    """Split each page into overlapping pieces and remember the page number."""
    chunks = []
    for page_no, page in enumerate(PdfReader(pdf).pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        for start in range(0, len(text), size - overlap):
            chunks.append({"page": page_no, "text": text[start:start + size]})
    return chunks


def embed(texts):
    # normalised vectors, so a dot product is the cosine similarity
    return embedder.encode(texts, normalize_embeddings=True)


def retrieve(question, chunks, vectors, k=4):
    scores = vectors @ embed([question])[0]
    best = np.argsort(scores)[::-1][:k]
    return [chunks[i] for i in best]


def answer(question, found):
    context = "\n\n".join(f"[page {c['page']}] {c['text']}" for c in found)
    prompt = (
        "Answer using only the context below. Mention the page number. "
        "If the answer is not there, say \"I don't know\".\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    reply = client.chat.completions.create(
        model=LLM,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return reply.choices[0].message.content
