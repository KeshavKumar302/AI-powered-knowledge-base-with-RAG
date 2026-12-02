# AI Knowledge Base (RAG with LangChain + ChromaDB)

Ingest PDFs, ask questions in a chat UI, and get answers grounded in the documents, with source citations (file + page + snippet).

## How it works

1. **Ingest**: PyPDFLoader reads each PDF page, RecursiveCharacterTextSplitter makes ~1000-char chunks (200 overlap), OpenAI embeddings turn them into vectors, ChromaDB stores them with metadata (file, page).
2. **Retrieve**: the question is embedded and the top-k similar chunks are fetched.
3. **Generate**: the LLM is told to answer only from the numbered chunks and cite them like [1], [2]. If the answer isn't there, it says so.
4. **Display**: Streamlit shows the answer, with an expandable Sources panel.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=your-key-here" > .env
```

## Run

```bash
mkdir data                      # drop 3-5 PDFs here (research papers / company docs)
python ingest.py                # build the vector DB (or upload from the app sidebar)
streamlit run app.py
```

## Project structure

```
rag.py            # ingest_pdfs() + ask(): the core RAG logic
ingest.py         # CLI to ingest ./data/*.pdf
app.py            # Streamlit chat UI
chroma_db/        # created automatically (persistent vector store)
data/             # your PDFs
```

## Test questions to try

- A specific fact that appears in one document (checks retrieval + citation page numbers)
- A question spanning two documents (checks multi-source answers)
- Something NOT in the documents (should say it couldn't find it)

## Ideas to level it up

- Swap OpenAI for Gemini (`langchain-google-genai`) in `rag.py`
- Add a similarity-score threshold so weak matches are rejected
- Use MMR search (`search_type="mmr"`) for more diverse chunks
- Add a reranker, or hybrid search (BM25 + vectors)
- Rewrite follow-up questions into standalone queries before retrieval
- Evaluate with a small Q&A set (e.g. 15 questions) and track hit rate
- Dockerize and deploy on Streamlit Community Cloud or Hugging Face Spaces
