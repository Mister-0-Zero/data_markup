# retrieval.py
from __future__ import annotations
from typing import List, Dict, Any, Tuple

from data_io import SheetsCfg, load_categories
from embeddings import (
    EmbeddingCfg,
    Embedder,
    Retriever,
    build_embedder_and_index,
    shortlist_for_name as _shortlist_for_name,
)


def build_retrieval(cfg: SheetsCfg, emb_cfg: EmbeddingCfg) -> Tuple[Embedder, Retriever, List[Dict[str, Any]]]:
    """Читает категории (с 291-й строки и только `Уровень 2==1`),
    строит эмбеддинги и индекс. Возвращает (embedder, retriever, cats_meta).
    cats_meta: список dict с полями {cat_name, cat_desc} в том же порядке, что и в индексе.
    """
    df_cats = load_categories(cfg)  # содержит cat_name, cat_desc
    emb, retr = build_embedder_and_index(df_cats, emb_cfg)
    # мета уже сохранена внутри retriever; но вернём для удобства
    cats_meta = retr.meta
    return emb, retr, cats_meta


def shortlist_for_name(name: str, embedder: Embedder, retriever: Retriever, *, k: int = 10, desc_trim: int = 300) -> List[Dict[str, Any]]:
    """Top-K кандидатов под данный name. Возвращает список словарей:
    [{"category": str, "description": str, "similarity": float}, ...]
    """
    return _shortlist_for_name(name, embedder, retriever, k=k, desc_trim=desc_trim)