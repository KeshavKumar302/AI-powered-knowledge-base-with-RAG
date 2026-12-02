"""Usage: python ingest.py   (ingests every PDF in ./data)"""
from pathlib import Path

from rag import ingest_pdfs

if __name__ == "__main__":
    pdfs = sorted(Path("data").glob("*.pdf"))
    if not pdfs:
        raise SystemExit("Put some PDFs in the ./data folder first.")
    n = ingest_pdfs(pdfs)
    print(f"Ingested {len(pdfs)} PDF(s) -> {n} chunks stored in ChromaDB.")
