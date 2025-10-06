from __future__ import annotations
import os
import pickle
from dataclasses import dataclass
from typing import Sequence, Optional, Dict, Any, Tuple
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # либы может не быть — дадим фолбэк
    SentenceTransformer = None  # type: ignore

try:
    import faiss  # type: ignore
except Exception:
    faiss = None  # type: ignore

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


@dataclass
class EmbeddingCfg:
    model_name: str = "intfloat/multilingual-e5-base"  # или "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    device: str = "cpu"
    dim: int = 384  # итоговая размерность при TF-IDF+SVD фолбэке
    store_dir: str = ".data/embeddings"  # по предпочтению пользователя


class Embedder:
    def __init__(self, cfg: EmbeddingCfg):
        self.cfg = cfg
        self._backend = None
        self._tfidf = None
        self._svd = None
        if SentenceTransformer is not None:
            try:
                self._backend = SentenceTransformer(cfg.model_name, device=cfg.device)
            except Exception:
                self._backend = None
        if self._backend is None:
            # Фолбэк: TF-IDF → SVD до cfg.dim
            self._tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=2)
            self._svd = TruncatedSVD(n_components=cfg.dim, random_state=42)

    def fit_corpus(self, texts: Sequence[str]) -> None:
        if self._backend is not None:
            return  # для SBERT обучения не нужно
        X = self._tfidf.fit_transform(texts)
        self._svd.fit(X)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._backend is not None:
            vecs = self._backend.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
            return vecs.astype(np.float32)
        X = self._tfidf.transform(texts)
        Z = self._svd.transform(X)
        # l2-нормализация
        norms = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
        Z = (Z / norms).astype(np.float32)
        return Z


class Retriever:
    def __init__(self, embeddings: np.ndarray, meta: Sequence[Dict[str, Any]], use_faiss: bool = True):
        self.emb = embeddings.astype(np.float32)
        self.meta = list(meta)
        self.use_faiss = use_faiss and (faiss is not None)
        if self.use_faiss:
            dim = self.emb.shape[1]
            index = faiss.IndexFlatIP(dim)
            faiss.normalize_L2(self.emb)  # на всякий случай
            index.add(self.emb)
            self.index = index
        else:
            self.nn = NearestNeighbors(metric="cosine")
            self.nn.fit(self.emb)

    def topk(self, query_vec: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        q = query_vec.astype(np.float32)
        if q.ndim == 1:
            q = q[None, :]
        if self.use_faiss:
            faiss.normalize_L2(q)
            sims, idx = self.index.search(q, k)  # inner product ~ cosine (после нормализации)
            # faiss возвращает по убыванию сходства
            return idx[0], sims[0]
        # sklearn отдаёт расстояние
        dists, idx = self.nn.kneighbors(q, n_neighbors=k)
        sims = 1.0 - dists[0]
        return idx[0], sims


def build_category_corpus(df_cats: pd.DataFrame) -> Tuple[Sequence[str], Sequence[Dict[str, Any]]]:
    texts = []
    meta = []
    for i, row in df_cats.iterrows():
        cat = str(row.get("cat_name", "")).strip()
        desc = str(row.get("cat_desc", "")).strip()
        text = f"{cat}. {desc}" if desc else cat
        # подсечём описания, чтобы не раздувать память (LLM увидит укороченное описание отдельно)
        texts.append(text)
        meta.append({"cat_name": cat, "cat_desc": desc})
    return texts, meta


def build_embedder_and_index(df_cats: pd.DataFrame, cfg: EmbeddingCfg) -> Tuple[Embedder, Retriever]:
    os.makedirs(cfg.store_dir, exist_ok=True)

    texts, meta = build_category_corpus(df_cats)

    emb = Embedder(cfg)
    emb.fit_corpus(texts)
    cat_vecs = emb.encode(texts)

    retr = Retriever(cat_vecs, meta)

    # сохраним артефакты (опционально)
    np.save(os.path.join(cfg.store_dir, "cat_vectors.npy"), cat_vecs)
    with open(os.path.join(cfg.store_dir, "cat_meta.pkl"), "wb") as f:
        pickle.dump(meta, f)
    if emb._backend is None:
        with open(os.path.join(cfg.store_dir, "tfidf.pkl"), "wb") as f:
            pickle.dump(emb._tfidf, f)
        with open(os.path.join(cfg.store_dir, "svd.pkl"), "wb") as f:
            pickle.dump(emb._svd, f)
    else:
        # просто запомним конфиг модели
        with open(os.path.join(cfg.store_dir, "sbert_model.txt"), "w", encoding="utf-8") as f:
            f.write(cfg.model_name)

    return emb, retr


def shortlist_for_name(name: str, embedder: Embedder, retriever: Retriever, k: int = 10, desc_trim: int = 300):
    qv = embedder.encode([name])[0]
    idx, sims = retriever.topk(qv, k=k)
    out = []
    for i, s in zip(idx, sims):
        m = retriever.meta[int(i)]
        desc = (m.get("cat_desc") or "").strip()
        if desc_trim and len(desc) > desc_trim:
            desc = desc[:desc_trim].rstrip() + "…"
        out.append({
            "category": m.get("cat_name"),
            "description": desc,
            "similarity": float(s),
        })
    return out