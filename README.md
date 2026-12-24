# Ask your PDF (RAG)

Upload a PDF, ask a question, get an answer with page numbers.

Flow: extract text (pypdf) -> overlapping chunks -> embeddings (all-MiniLM-L6-v2)
-> top 4 by cosine similarity -> LLM (gpt-oss-20b on Groq) answers from those chunks only.

## Run (Windows PowerShell)
    pip install -r requirements.txt
    $env:GROQ_API_KEY="your_key"
    streamlit run app.py

## Evaluate retrieval
Make questions.csv with the columns question,page, then:

    python evaluate.py doc.pdf questions.csv

## Limits
Scanned PDFs are not supported. One PDF at a time.
