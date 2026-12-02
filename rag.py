"""Core RAG logic: ingest PDFs into ChromaDB, retrieve chunks, answer with citations."""
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CHROMA_DIR = "chroma_db"
COLLECTION = "knowledge_base"
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a knowledge-base assistant. Answer the question using ONLY the
numbered context passages below. Cite the passages you used inline like [1] or [2][3].
If the context does not contain the answer, say "I couldn't find that in the documents."
Do not use outside knowledge.

Context:
{context}
"""


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=OpenAIEmbeddings(model=EMBED_MODEL),
        persist_directory=CHROMA_DIR,
    )


def ingest_pdfs(pdf_paths: list[Path], chunk_size: int = 1000, chunk_overlap: int = 200) -> int:
    """Load PDFs, split into chunks, store in Chroma. Returns number of chunks added."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs, ids = [], []
    for path in pdf_paths:
        path = Path(path)
        pages = PyPDFLoader(str(path)).load()
        for page in pages:
            page.metadata["source"] = path.name
            page.metadata["page"] = int(page.metadata.get("page", 0)) + 1  # 1-indexed
        chunks = splitter.split_documents(pages)
        for i, chunk in enumerate(chunks):
            docs.append(chunk)
            ids.append(f"{path.name}-{i}")  # stable ids -> re-ingesting updates, not duplicates
    if docs:
        get_vectorstore().add_documents(docs, ids=ids)
    return len(docs)


def ask(question: str, history: list[dict] | None = None, k: int = 4) -> dict:
    """Return {"answer": str, "sources": [{"id", "file", "page", "snippet"}]}."""
    vs = get_vectorstore()
    hits = vs.similarity_search(question, k=k)
    if not hits:
        return {"answer": "The knowledge base is empty. Ingest some PDFs first.", "sources": []}

    context = "\n\n".join(
        f"[{i}] ({d.metadata['source']}, p.{d.metadata['page']})\n{d.page_content}"
        for i, d in enumerate(hits, 1)
    )
    messages = [("system", SYSTEM_PROMPT.format(context=context))]
    for turn in (history or [])[-6:]:  # last few turns for follow-up questions
        messages.append((turn["role"], turn["content"]))
    messages.append(("human", question))

    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    answer = llm.invoke(messages).content

    sources = [
        {
            "id": i,
            "file": d.metadata["source"],
            "page": d.metadata["page"],
            "snippet": d.page_content[:300].replace("\n", " ") + "...",
        }
        for i, d in enumerate(hits, 1)
    ]
    return {"answer": answer, "sources": sources}
