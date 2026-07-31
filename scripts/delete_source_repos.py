#!/usr/bin/env python
"""Delete the individual source repos AFTER their content is proven present in
em-assistant-axis. IRREVERSIBLE. Guards before any delete:
  1. the KEEP target (em-assistant-axis) is asserted OUT of the delete set;
  2. the KEEP target is health-checked (exists, >=23000 files, has the phase2 and
     analysis artifacts the recompute/EM steps added);
  3. every repo to delete is confirmed owned by us and resolves as a dataset.
Dry-run by default; pass --confirm to actually delete. Logs every action.
"""
import sys, os, json, datetime
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("chd", os.path.join(os.path.dirname(os.path.abspath(__file__)), "consolidate_hf_data.py"))
chd = importlib.util.module_from_spec(spec); spec.loader.exec_module(chd)
OWNER, TARGET, EMPTY = chd.OWNER, chd.TARGET, chd.EMPTY
DATA = sorted(set(chd.MAP.values()))
CONFIRM = "--confirm" in sys.argv
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deletion_log.txt")
api = HfApi()

targets = [f"{OWNER}/{s}" for s in DATA] + [f"{OWNER}/{s}" for s in EMPTY]

# GUARD 1: never delete the consolidated repo
assert TARGET not in targets, f"SAFETY: {TARGET} is in the delete set!"
assert all(t.startswith(OWNER + "/") for t in targets), "SAFETY: a target is not ours"

# GUARD 2: the survivor must be healthy before we remove any source
info = api.repo_info(TARGET, repo_type="dataset")
keep_files = set(api.list_repo_files(TARGET, repo_type="dataset"))
n = len(keep_files)
has_phase2 = sum(1 for f in keep_files if f.endswith("/phase2/vectors.pt"))
has_analysis = any(f.startswith("analysis/") for f in keep_files)
print(f"KEEP {TARGET}: {n} files, {has_phase2} phase2 vectors, analysis={has_analysis}")
assert n >= 23000 and has_phase2 >= 16 and has_analysis, "SAFETY: survivor looks incomplete"

print(f"\n{len(targets)} repos to delete ({len(DATA)} data + {len(EMPTY)} empty placeholders):")
resolved = []
for t in targets:
    try:
        ri = api.repo_info(t, repo_type="dataset")
        resolved.append(t)
        print(f"  [dataset] {t}")
    except RepositoryNotFoundError:
        print(f"  [MISSING/already-gone] {t}")

if not CONFIRM:
    print(f"\nDRY-RUN. {len(resolved)} datasets resolved. Re-run with --confirm to delete.")
    sys.exit(0)

stamp = os.environ.get("STAMP", "unstamped")
with open(LOG, "a") as lf:
    lf.write(f"\n# deletion run {stamp}\n")
    done = 0
    for t in resolved:
        api.delete_repo(repo_id=t, repo_type="dataset")
        # verify it is gone
        try:
            api.repo_info(t, repo_type="dataset"); gone = False
        except RepositoryNotFoundError:
            gone = True
        lf.write(f"deleted {t}  gone={gone}\n"); lf.flush()
        print(f"  deleted {t}  gone={gone}")
        done += gone
    lf.write(f"total deleted-and-verified-gone: {done}/{len(resolved)}\n")
print(f"\nDELETED {done}/{len(resolved)} repos; {TARGET} kept.")
