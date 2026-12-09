"""OPTIONAL: build a JSONL corpus from the Semantic Scholar Graph API (needs internet; an API key
is strongly recommended: https://www.semanticscholar.org/product/api).

    export S2_API_KEY=...
    python scripts/fetch_semantic_scholar.py --query "machine learning" --years 2012-2024 \
        --limit 50000 --out data/s2_ml.jsonl.gz

NOTE: written against the public API docs but NOT executed in the build sandbox (no network).
Check field names against the current API reference before a long run.  The bulk-search endpoint
returns up to 1000 papers per page; `references` come back as lists of {paperId}.
Output matches the JSONL schema of `paperrec.data.loaders.load_jsonl`.
"""
import argparse
import gzip
import json
import os
import time

import requests

BASE = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
FIELDS = "paperId,title,abstract,year,references.paperId"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True); ap.add_argument("--years", default="2010-2024")
    ap.add_argument("--limit", type=int, default=50_000); ap.add_argument("--out", required=True)
    ap.add_argument("--fields-of-study", default="Computer Science")
    a = ap.parse_args()
    headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}
    params = {"query": a.query, "year": a.years, "fields": FIELDS, "fieldsOfStudy": a.fields_of_study,
              "openAccessPdf": "", "minCitationCount": 0}
    n, token = 0, None
    with gzip.open(a.out, "wt", encoding="utf-8") as fh:
        while n < a.limit:
            p = dict(params, **({"token": token} if token else {}))
            r = requests.get(BASE, params=p, headers=headers, timeout=60)
            if r.status_code == 429:
                time.sleep(5); continue
            r.raise_for_status()
            js = r.json()
            for x in js.get("data", []):
                if not x.get("abstract") or not x.get("year"):
                    continue
                fh.write(json.dumps({"id": x["paperId"], "title": x["title"], "abstract": x["abstract"],
                                     "year": x["year"],
                                     "references": [y["paperId"] for y in (x.get("references") or []) if y.get("paperId")]}) + "\n")
                n += 1
            token = js.get("token")
            print(n, "papers", flush=True)
            if not token:
                break
            time.sleep(1.0 if headers else 3.0)


if __name__ == "__main__":
    main()
