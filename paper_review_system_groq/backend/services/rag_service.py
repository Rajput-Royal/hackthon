"""
RAG Service: Lightweight Retrieval-Augmented Generation using TF-IDF.
No heavy ML dependencies (no PyTorch/TensorFlow).
Splits paper into chunks, embeds with TF-IDF, retrieves relevant context.
"""

import re
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RAGService:
    """
    In-memory RAG using TF-IDF vectorization.
    Stores paper chunks keyed by paper_id.
    """

    def __init__(self):
        self._store: Dict[str, Dict] = {}  # paper_id -> {chunks, vectors, metadata}
        self._global_vectorizer: Optional[TfidfVectorizer] = None

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 350,
        overlap: int = 50,
    ) -> List[Tuple[str, Dict]]:
        """
        Split text into overlapping chunks.
        Returns list of (chunk_text, metadata) tuples.
        Handles edge cases: empty text, very short text, single sentence.
        """
        if not text or not text.strip():
            return []

        # Split into sentences
        sentence_endings = re.compile(r"(?<=[.!?])\s+")
        sentences = sentence_endings.split(text.replace("\n", " "))
        sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]

        if not sentences:
            return [(text[:chunk_size], {"chunk_index": 0})]

        chunks = []
        current_words = []
        chunk_index = 0

        for sentence in sentences:
            words = sentence.split()
            current_words.extend(words)

            if len(current_words) >= chunk_size:
                chunk_text = " ".join(current_words)
                chunks.append((chunk_text, {"chunk_index": chunk_index}))
                chunk_index += 1
                # Keep overlap
                current_words = current_words[-overlap:] if overlap > 0 else []

        # Add remaining
        if current_words:
            chunk_text = " ".join(current_words)
            if chunk_text.strip():
                chunks.append((chunk_text, {"chunk_index": chunk_index}))

        return chunks

    def store_paper(self, paper_id: str, sections: Dict[str, str]) -> int:
        """
        Chunk and store paper sections.
        Returns number of chunks stored.
        """
        all_chunks = []
        all_metadata = []

        section_order = [
            "abstract",
            "introduction",
            "related_work",
            "methodology",
            "results",
            "discussion",
            "conclusion",
            "references",
            "other",
        ]

        for section_name in section_order:
            content = sections.get(section_name, "")
            if not content or section_name == "full_text":
                continue

            section_chunks = self.chunk_text(content)
            for chunk_text, meta in section_chunks:
                all_chunks.append(chunk_text)
                all_metadata.append({**meta, "section": section_name})

        if not all_chunks:
            # Fallback: use full text
            full_text = sections.get("full_text", "")
            if full_text:
                full_chunks = self.chunk_text(full_text)
                for chunk_text, meta in full_chunks:
                    all_chunks.append(chunk_text)
                    all_metadata.append({**meta, "section": "full_text"})

        if not all_chunks:
            return 0

        # Build TF-IDF vectors
        try:
            vectorizer = TfidfVectorizer(
                max_features=8000,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
            )
            vectors = vectorizer.fit_transform(all_chunks)

            self._store[paper_id] = {
                "chunks": all_chunks,
                "vectors": vectors,
                "metadata": all_metadata,
                "vectorizer": vectorizer,
            }
            return len(all_chunks)

        except Exception as e:
            # Store without vectors as fallback
            self._store[paper_id] = {
                "chunks": all_chunks,
                "vectors": None,
                "metadata": all_metadata,
                "vectorizer": None,
            }
            return len(all_chunks)

    def retrieve_relevant(
        self,
        query: str,
        paper_id: str,
        n_results: int = 5,
        section_filter: Optional[str] = None,
    ) -> List[Dict]:
        """
        Retrieve most relevant chunks for a query.
        Returns list of dicts with 'text', 'section', 'score'.
        """
        if paper_id not in self._store:
            return []

        store = self._store[paper_id]
        chunks = store["chunks"]
        metadata = store["metadata"]

        if not chunks:
            return []

        # Filter by section if requested
        if section_filter:
            filtered_indices = [
                i
                for i, m in enumerate(metadata)
                if m.get("section") == section_filter
            ]
            if filtered_indices:
                filtered_chunks = [chunks[i] for i in filtered_indices]
                filtered_meta = [metadata[i] for i in filtered_indices]
            else:
                filtered_chunks, filtered_meta, filtered_indices = chunks, metadata, list(range(len(chunks)))
        else:
            filtered_chunks = chunks
            filtered_meta = metadata
            filtered_indices = list(range(len(chunks)))

        if not filtered_chunks:
            return []

        # TF-IDF retrieval
        vectorizer = store.get("vectorizer")
        vectors = store.get("vectors")

        if vectorizer and vectors is not None:
            try:
                query_vec = vectorizer.transform([query])
                # Get vectors for filtered chunks
                filtered_vectors = vectors[filtered_indices]
                similarities = cosine_similarity(query_vec, filtered_vectors)[0]

                top_n = min(n_results, len(filtered_chunks))
                top_indices = np.argsort(similarities)[::-1][:top_n]

                return [
                    {
                        "text": filtered_chunks[i],
                        "section": filtered_meta[i].get("section", "unknown"),
                        "score": float(similarities[i]),
                    }
                    for i in top_indices
                    if similarities[i] > 0.01  # Filter near-zero relevance
                ]
            except Exception:
                pass

        # Fallback: return first n chunks
        return [
            {
                "text": filtered_chunks[i],
                "section": filtered_meta[i].get("section", "unknown"),
                "score": 1.0,
            }
            for i in range(min(n_results, len(filtered_chunks)))
        ]

    def get_section_summary(self, paper_id: str, section: str, max_chars: int = 1500) -> str:
        """Get the full content of a section (up to max_chars)."""
        if paper_id not in self._store:
            return ""

        store = self._store[paper_id]
        section_chunks = [
            chunk
            for chunk, meta in zip(store["chunks"], store["metadata"])
            if meta.get("section") == section
        ]

        full_section = " ".join(section_chunks)
        return full_section[:max_chars]

    def paper_exists(self, paper_id: str) -> bool:
        return paper_id in self._store

    def delete_paper(self, paper_id: str):
        """Clean up stored paper data."""
        if paper_id in self._store:
            del self._store[paper_id]
