"""Upload every corpus file under resources/ through POST /api/documents.

Idempotent: the API dedupes by sha256 and answers {"duplicate": true} for files it already has.

Run: uv run python scripts/seed_corpus.py [--api http://localhost:8010] [--limit N] [--sources a,b]
  --limit N    upload at most N files per source (quick demo subset)
  --sources    only these sources (names below)
"""

import argparse
from pathlib import Path

import httpx

RESOURCES = Path(__file__).resolve().parents[1] / "resources"

# source name -> (folder, glob). The source name is stored on the document row.
SOURCES = {
    "research_papers": ("research_papers", "*.pdf"),
    "seaports": ("india_seaports_pdfs", "*.pdf"),
    "sec_10k": ("sec_edgar_10k/pdfs", "*.pdf"),
    "pubtabnet": ("pubtabnet/images", "*.png"),
    "docvqa": ("docvqa/images", "*.png"),
}
MIME = {".pdf": "application/pdf", ".png": "image/png"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload the resources/ corpus through the API")
    parser.add_argument("--api", default="http://localhost:8010")
    parser.add_argument("--limit", type=int, help="max files per source")
    parser.add_argument("--sources", help=f"comma-separated subset of {','.join(SOURCES)}")
    args = parser.parse_args()

    chosen = args.sources.split(",") if args.sources else list(SOURCES)
    new = duplicate = failed = 0
    with httpx.Client(base_url=args.api, timeout=300) as client:
        for source in chosen:
            folder, pattern = SOURCES[source]
            files = sorted((RESOURCES / folder).glob(pattern))[: args.limit]
            for path in files:
                with path.open("rb") as fh:
                    response = client.post(
                        "/api/documents",
                        files={"file": (path.name, fh, MIME[path.suffix])},
                        data={"source": source},
                    )
                if response.status_code != 200:
                    failed += 1
                    print(f"FAIL {source}/{path.name}: {response.status_code} {response.text[:200]}")
                    continue
                body = response.json()
                duplicate += body["duplicate"]
                new += not body["duplicate"]
                print(f"{'dup ' if body['duplicate'] else 'new '} {source}/{path.name} -> {body['id']}")
    print(f"\n{new} new, {duplicate} already present, {failed} failed")


if __name__ == "__main__":
    main()
