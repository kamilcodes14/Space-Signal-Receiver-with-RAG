"""Bounded, provenance-aware lookup. Similarity is a heuristic, not proof."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / 'rag_index'
MAX_TOP_K = 8
MAX_POOL = 64
MIN_SIMILARITY = 0.25


class Retriever:
    def __init__(self):
        import faiss
        from sentence_transformers import SentenceTransformer
        index_path = INDEX_DIR / 'index.faiss'
        meta_path = INDEX_DIR / 'metadata.json'
        if not index_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError('Rebuild the research index.')
        self.index = faiss.read_index(str(index_path))
        with meta_path.open(encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('schema_version') != 2:
            raise FileNotFoundError('Rebuild the research index with schema version 2.')
        self.records = meta['records']
        if len(self.records) != self.index.ntotal:
            raise FileNotFoundError('Index and metadata disagree; rebuild the index.')
        self.model = SentenceTransformer(meta['model'])

    def search(self, query: str, top_k: int = 5, source_type: str | None = None):
        import numpy as np
        if not isinstance(query, str) or not query.strip() or len(query) > 1500:
            raise ValueError('Invalid search query.')
        if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
            raise ValueError('top_k must be an integer between 1 and 8.')
        if source_type not in (None, 'doc', 'log'):
            raise ValueError('Unknown source type.')
        query_vec = np.asarray(self.model.encode([query], normalize_embeddings=True), dtype='float32')
        pool = min(self.index.ntotal, MAX_POOL)
        if pool <= 0:
            return []
        scores, indices = self.index.search(query_vec, pool)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.records) or not np.isfinite(score) or score < MIN_SIMILARITY:
                continue
            r = self.records[idx]
            if source_type and r['source_type'] != source_type:
                continue
            # AI-generated image captions are interpretations, not primary evidence.
            if r.get('modality') != 'text':
                continue
            if not all(r.get(k) for k in ('text', 'source', 'sha256', 'id')):
                continue
            results.append({**r, 'score': float(score)})
            if len(results) >= top_k:
                break
        return results
