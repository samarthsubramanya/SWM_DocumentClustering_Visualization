#!/usr/bin/env python3
"""Load 20 Newsgroups (or PubMed, --corpus pubmed) into Postgres. Run once; downstream scripts read from the DB."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from swm import db, ingest  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", default=ingest.corpus(), choices=["20ng", "pubmed"],
                   help="default: SWM_CORPUS. pubmed: use its own database, e.g. POSTGRES_DB=swm_pubmed SWM_CORPUS=pubmed")
    p.add_argument("--subset", default="all", choices=["train", "test", "all"], help="20ng only")
    p.add_argument("--min-tokens", type=int, default=20)
    p.add_argument("--archive", type=Path, default=ingest.DEFAULT_ARCHIVE,
                   help="20news-bydate.tar.gz; downloaded here if missing")
    p.add_argument("--refresh", action="store_true",
                   help="pubmed only: search PubMed again instead of re-fetching data/pubmed_pmids.tsv")
    args = p.parse_args()

    db.init_schema()
    if args.corpus == "pubmed":
        from swm.ingest.pubmed import load_pubmed

        docs = load_pubmed(min_tokens=args.min_tokens, refresh=args.refresh)
    else:
        docs = ingest.load_20ng(args.subset, args.min_tokens, args.archive)
    ingest.save_documents(docs)
    print(f"Stored {len(docs)} documents.")
