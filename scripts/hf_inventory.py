#!/usr/bin/env python
"""Print the current inventory of persona-vector datasets on HuggingFace.

Queries the account live, so it is the ground truth for `docs/DATA.md`. Run it whenever a run
lands or you suspect the docs have drifted:

    python scripts/hf_inventory.py
    python scripts/hf_inventory.py --markdown     # table ready to paste into docs/DATA.md
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi

ACCOUNT = "unrulyabstractions"
CONSOLIDATED = f"{ACCOUNT}/bluedot-tais-project"


def probe(api, repo):
    try:
        files = api.list_repo_files(repo, repo_type="dataset")
    except Exception as exc:                     # private, deleted, or rate limited
        return dict(repo=repo, error=str(exc)[:60])
    vec = [f for f in files if f.startswith(("vectors/", "role_vectors/")) and f.endswith(".pt")]
    axis = any(f.endswith(("axis.pt", "assistant_axis.pt")) and "/" not in f for f in files)
    return dict(
        repo=repo.split("/")[-1],
        vectors=len(vec),
        axis=axis,
        responses=len([f for f in files if f.startswith("responses/")]),
        scores=len([f for f in files if f.startswith("scores/")]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", action="store_true", help="emit a markdown table")
    args = ap.parse_args()

    api = HfApi()
    repos = sorted(d.id for d in api.list_datasets(author=ACCOUNT) if "axis" in d.id)
    rows = [r for r in ThreadPoolExecutor(16).map(lambda r: probe(api, r), repos) if r]
    live = [r for r in rows if not r.get("error") and r["vectors"] > 0 and r["axis"]]
    empty = [r for r in rows if not r.get("error") and r["vectors"] == 0]

    if args.markdown:
        print("| dataset | vec | axis | responses |")
        print("|---|---|---|---|")
        for r in live:
            print(f"| `{r['repo']}` | {r['vectors']} | ✓ | {r['responses'] or '—'} |")
    else:
        print(f"{'dataset':<46} {'vec':>5} {'axis':>5} {'resp':>6} {'scores':>7}")
        for r in live:
            print(f"{r['repo']:<46} {r['vectors']:>5} {str(r['axis']):>5} "
                  f"{r['responses']:>6} {r['scores']:>7}")

    print(f"\n{len(live)} runs with vectors + axis")
    if empty:
        print(f"{len(empty)} empty repos: {', '.join(r['repo'] for r in empty)}")

    try:
        n = len(api.list_repo_files(CONSOLIDATED, repo_type="dataset"))
        print(f"\nconsolidated archive {CONSOLIDATED}: {n} files "
              f"(mirror only, see docs/DATA.md for what it is missing)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
