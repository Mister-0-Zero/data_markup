from __future__ import annotations
import argparse
import os

from data_io import SheetsCfg
from embeddings import EmbeddingCfg
from retrieval import build_retrieval
from llm_client import LLMClient, LLMConfig
from labeling import LabelingCfg, run_labeling


def parse_args():
    p = argparse.ArgumentParser(description="Label products with Llama-70B using a shortlist of categories")
    p.add_argument("--excel", required=True, help="Путь к Excel-файлу")
    p.add_argument("--sheet-cats", default="Категории")
    p.add_argument("--sheet-names", default="Наименования")
    p.add_argument("--start-row-cats", type=int, default=291)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--desc-trim", type=int, default=300)
    p.add_argument("--dry-run", action="store_true", help="Не писать в Excel, только логировать и печатать итог")
    p.add_argument("--api-key", default=None, help="GROQ_API_KEY (если не задан в окружении)")
    p.add_argument("--model", default="llama-3.1-70b-versatile")
    p.add_argument("--timeout", type=int, default=40)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--emb-model", default="intfloat/multilingual-e5-base")
    p.add_argument("--emb-dim", type=int, default=384)
    p.add_argument("--store-dir", default=".data/embeddings")
    return p.parse_args()


def main():
    args = parse_args()

    # Конфиг таблиц
    sheets_cfg = SheetsCfg(
        path=args.excel,
        sheet_cats=args.sheet_cats,
        sheet_names=args.sheet_names,
        start_row_cats=args.start_row_cats,
    )

    # Эмбеддер + ретривер
    emb_cfg = EmbeddingCfg(model_name=args.emb_model, dim=args.emb_dim, store_dir=args.store_dir)
    embedder, retriever, _ = build_retrieval(sheets_cfg, emb_cfg)

    # LLM клиент
    llm_cfg = LLMConfig(
        api_key=args.api_key or os.environ.get("GROQ_API_KEY"),
        model=args.model,
        timeout=args.timeout,
        max_retries=args.max_retries,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    client = LLMClient(llm_cfg)

    # Разметка
    lab_cfg = LabelingCfg(topk=args.topk, desc_trim=args.desc_trim, dry_run=args.dry_run)
    df_out = run_labeling(sheets_cfg, embedder, retriever, client, lab_cfg)

    # Итог
    print(
        f"Готово. Строк обработано: {len(df_out)}. "
        f"{'Файл обновлён (check/comment).' if not args.dry_run else 'Без записи в Excel.'}"
    )


if __name__ == "__main__":
    main()
