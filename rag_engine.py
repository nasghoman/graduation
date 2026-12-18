from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RAG_DIR = Path("rag_docs")


def _read_file_text(file_path: Path) -> str:
    if file_path.suffix.lower() in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    if file_path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(file_path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            return ""
    return ""


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


class LocalRAG:
    def __init__(self, docs_dir: Path = RAG_DIR):
        self.docs_dir = docs_dir
        self.chunks: list[dict] = []
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = None
        self._build_index()

    def _build_index(self) -> None:
        if not self.docs_dir.exists():
            return
        for path in sorted(self.docs_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in {".txt", ".md", ".pdf"}:
                raw_text = _read_file_text(path)
                for chunk in _chunk_text(raw_text):
                    self.chunks.append({"source": path.name, "text": chunk})
        if self.chunks:
            texts = [c["text"] for c in self.chunks]
            self.matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not self.chunks or self.matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0.05:
                results.append(
                    {
                        "source": self.chunks[idx]["source"],
                        "text": self.chunks[idx]["text"],
                        "score": float(scores[idx]),
                    }
                )
        return results
