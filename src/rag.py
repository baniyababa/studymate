"""
rag.py — Document ingestion, chunking, embedding, and retrieval.
Supports .txt and .pdf files. Uses sentence-transformers + ChromaDB.
"""

import os
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------

def load_documents(path: str) -> list[dict]:
    """
    Load documents from a file or directory.
    Returns list of {"text": ..., "source": filename}.
    """
    docs = []
    p = Path(path)

    if p.is_file():
        files = [p]
    elif p.is_dir():
        files = list(p.glob("*.txt")) + list(p.glob("*.pdf"))
    else:
        print(f"⚠️  Path not found: {path}")
        return docs

    for f in files:
        if f.suffix == ".txt":
            text = f.read_text(encoding="utf-8", errors="ignore")
            docs.append({"text": text, "source": f.name})
        elif f.suffix == ".pdf":
            text = _read_pdf(str(f))
            if text:
                docs.append({"text": text, "source": f.name})

    return docs


def _read_pdf(filepath: str) -> str:
    """Extract text from a PDF file."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(filepath)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    except ImportError:
        try:
            # fallback to pypdf
            from pypdf import PdfReader
            reader = PdfReader(filepath)
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""
            return text
        except ImportError:
            print(f"  ⚠️  Skipping {filepath} — install PyMuPDF or pypdf to read PDFs")
            return ""


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_documents(docs: list[dict], chunk_size: int = 3, overlap: int = 1) -> list[dict]:
    """
    Split documents into overlapping chunks of `chunk_size` sentences.
    Each chunk keeps its source filename.
    """
    all_chunks = []

    for doc in docs:
        text = doc["text"]
        source = doc["source"]

        # split into sentences
        sentences = re.split(r"(?<=[.!?])\s+", text)
        sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]

        i = 0
        chunk_num = 0
        while i < len(sentences):
            window = sentences[i : i + chunk_size]
            chunk_text = " ".join(window)
            all_chunks.append({
                "text": chunk_text,
                "source": source,
                "chunk_id": f"{source}::chunk_{chunk_num}",
            })
            chunk_num += 1
            i += chunk_size - overlap

    return all_chunks


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

class KnowledgeBase:
    """Wraps ChromaDB for document embedding and retrieval."""

    def __init__(self):
        self.embedder = None
        self.client = chromadb.Client()
        self.collection = None
        self.ready = False

    def build(self, chunks: list[dict]):
        """Embed chunks and store in ChromaDB."""
        if not chunks:
            return

        print("⏳  Building knowledge base...")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        # clean slate
        try:
            self.client.delete_collection("studymate_docs")
        except Exception:
            pass

        self.collection = self.client.create_collection(
            name="studymate_docs",
            metadata={"hnsw:space": "cosine"},
        )

        texts = [c["text"] for c in chunks]
        sources = [c["source"] for c in chunks]
        ids = [c["chunk_id"] for c in chunks]
        embeddings = self.embedder.encode(texts).tolist()

        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=[{"source": s} for s in sources],
            ids=ids,
        )

        self.ready = True
        print(f"✅  Indexed {len(chunks)} chunks from {len(set(sources))} document(s).\n")

    def add_chunk(self, text: str, source: str):
        """Add a single new chunk to the knowledge base at runtime."""
        if not self.ready or not self.embedder:
            return False
        chunk_id = f"{source}::runtime_{self.collection.count()}"
        embedding = self.embedder.encode([text]).tolist()
        self.collection.add(
            documents=[text],
            embeddings=embedding,
            metadatas=[{"source": source}],
            ids=[chunk_id],
        )
        return True

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Retrieve the top-k most relevant chunks for a query."""
        if not self.ready or not self.embedder:
            return []

        query_emb = self.embedder.encode([query]).tolist()
        results = self.collection.query(
            query_embeddings=query_emb,
            n_results=top_k,
        )

        out = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            out.append({
                "text": doc,
                "source": meta["source"],
                "relevance": round(1 - dist, 3),  # cosine similarity
            })
        return out

    def format_context(self, chunks: list[dict]) -> str:
        """Format retrieved chunks into a context string for the LLM prompt."""
        if not chunks:
            return ""
        parts = []
        for i, c in enumerate(chunks, 1):
            parts.append(f"[Source: {c['source']} | Relevance: {c['relevance']}]\n{c['text']}")
        return "\n\n".join(parts)
