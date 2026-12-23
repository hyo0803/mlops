"""Индекс для RAG-чата: описания объявлений Циана -> SQLite + эмбеддинги Ollama.

    python -m estate.data.rag_index --src data/raw/cian --db features/listings.db

Хранение и векторный поиск — service/vector_store.py (sqlite-vec), запись документов —
extract_descriptions.save_listings / index_embeddings из шаблона курса.
"""
import argparse
import os

from estate.data.cian import parse, read_exports
from extract_descriptions import index_embeddings, save_listings
from service import vector_store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/cian")
    ap.add_argument("--db", default="features/listings.db")
    args = ap.parse_args()

    items = [it for it in parse(read_exports(args.src)) if it["description"]]
    os.makedirs(os.path.dirname(args.db), exist_ok=True)
    saved = save_listings(items, args.db)
    stats = index_embeddings(
        items, args.db,
        os.getenv("OLLAMA_EMBED_MODEL", vector_store.DEFAULT_EMBED_MODEL),
        os.getenv("OLLAMA_URL", vector_store.DEFAULT_OLLAMA_URL),
    )
    print(f"rag_index: {saved} описаний, в индексе {stats['total']} (новых {stats['indexed']}) -> {args.db}")


if __name__ == "__main__":
    main()
