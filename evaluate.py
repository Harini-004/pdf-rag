"""Usage: python evaluate.py doc.pdf questions.csv  (columns: question,page)"""
import csv
import sys
from rag import load_chunks, embed, retrieve

chunks = load_chunks(sys.argv[1])
vectors = embed([c["text"] for c in chunks])

with open(sys.argv[2], encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

hits = 0
for row in rows:
    pages = [c["page"] for c in retrieve(row["question"], chunks, vectors)]
    ok = int(row["page"]) in pages
    hits += ok
    print("HIT " if ok else "MISS", row["question"], pages)

print(f"Retrieval hit rate: {hits}/{len(rows)}")
