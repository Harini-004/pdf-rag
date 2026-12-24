# Ask your PDF (RAG)  App Link : https://ask-questions-from-pdf-rag.streamlit.app/

Upload a text-based PDF, ask a question, and get an answer with page numbers. If the answer is not in the retrieved text, the model is told to say "I don't know".

## How it works

1. Extract text from each page (pypdf)
2. Split it into 800-character chunks with 150 characters of overlap
3. Embed the chunks (sentence-transformers, all-MiniLM-L6-v2)
4. Retrieve the 4 chunks most similar to the question (cosine similarity)
5. Send only those chunks to the LLM (gpt-oss-20b on Groq)

## Run (Windows PowerShell)

```
python -m pip install -r requirements.txt
$env:GROQ_API_KEY="your_key"
python -m streamlit run app.py
```

## Evaluation

Tested with 15 questions on the 8-page UGC NET Computer Science syllabus. A hit means the correct page appears among the retrieved chunks.

| Chunk size | Correct page in top 4 | Correct page ranked first |
|---|---|---|
| 800 | 14/15 | 13/15 |
| 400 | 14/15 | 12/15 |

Missed at both sizes: "Which unit has dynamic programming?"

This measures retrieval only, not the quality of the generated answers.

```
python evaluate.py "your.pdf" questions.csv
```

## Limitations

- Whole-document summaries are incomplete, because only 4 chunks reach the model.
- Scanned PDFs are not supported.
- One PDF at a time.

## Next steps

- Hybrid (keyword + embedding) search for exact terms
- Section-by-section summarisation
