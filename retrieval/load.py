"""Load the parsed corpus and one retrieval index into Postgres.

    python -m retrieval.load --config configs/retrieval.yaml [--index-name NAME] [--force]

An index is identified by its name (default: the config's `name`) and recorded
with a signature: the chunking settings, the embedder and the corpus version.
`ensure_index` reloads only when that signature changes, so the eval runner and
the API can call it on every start.
"""

import argparse
from pathlib import Path
from typing import Any

import yaml

from core.settings import PROJECT_ROOT, get_settings
from ingest.chunking import Chunk
from ingest.fetch import load_manifest
from ingest.parse import load_corpus
from ingest.schema import Clause
from retrieval.pipeline import build_chunks, build_embedder
from retrieval.store import PgStore


def index_signature(config: dict[str, Any], corpus_version: str | None) -> dict[str, Any]:
    retrieval = config.get("retrieval", {})
    return {
        "chunking": config["chunking"],
        "embedder": retrieval.get("embedder") if retrieval.get("method") != "bm25" else None,
        "corpus_version": corpus_version,
    }


def ensure_index(
    store: PgStore,
    config: dict[str, Any],
    clauses: list[Clause],
    index_name: str | None = None,
    force: bool = False,
) -> tuple[str, list[Chunk]]:
    """The index's name and chunks, loading corpus and index first if they're stale."""
    manifest = load_manifest(get_settings().corpus_manifest_path)
    name = index_name or config["name"]
    signature = index_signature(config, manifest.get("corpus_version"))
    store.init_schema()
    if not force and store.index_config(name) == signature:
        return name, store.chunks(name)

    docs = [d | {"corpus_version": manifest.get("corpus_version")} for d in manifest["documents"]]
    store.load_corpus(docs, clauses)
    titles = {d["doc_id"]: d["title"] for d in manifest["documents"]}
    chunks = build_chunks(clauses, config["chunking"], titles)
    embedder_cfg = signature["embedder"]
    embeddings = None
    if embedder_cfg:
        embeddings = build_embedder(embedder_cfg).passages([c.index_text for c in chunks])
    store.load_index(
        name,
        signature,
        chunks,
        embeddings,
        embedder_cfg["model"] if embedder_cfg else None,
        manifest.get("corpus_version"),
    )
    return name, chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the corpus and an index into Postgres.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "retrieval.yaml")
    parser.add_argument("--index-name", default=None)
    parser.add_argument("--force", action="store_true", help="reload even if up to date")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    store = PgStore.connect(get_settings().database_url)
    name, chunks = ensure_index(store, config, load_corpus(), args.index_name, args.force)
    print(f"index {name!r}: {len(chunks)} chunks")


if __name__ == "__main__":
    main()
