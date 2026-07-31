#!/usr/bin/env python
"""EXHAUSTIVE content check of every mixed-storage file before any irreversible
delete of the source repos. The .pt vectors are already hash-identical and all
six families recompute bit-exactly; the only sample-verified remainder is the
response jsonls, stored as git blobs in the source and LFS in the target (so a
metadata sha256-vs-sha1 comparison can't match). Here we prove each one by
downloading the TARGET content and computing its git blob SHA-1, then comparing
to the SOURCE blob_id (the source repo's git object hash). Equal hashes => the
target content is byte-identical to the source. No source download needed.
Throttle-safe against HF's 5000-resolves/5min limit.
"""
import os, sys, time, hashlib
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("chd", os.path.join(os.path.dirname(os.path.abspath(__file__)), "consolidate_hf_data.py"))
chd = importlib.util.module_from_spec(spec); spec.loader.exec_module(chd)
MAP, OWNER, TARGET = chd.MAP, chd.OWNER, chd.TARGET
api = HfApi()


def git_sha1(b):
    h = hashlib.sha1(); h.update(b"blob " + str(len(b)).encode() + b"\0"); h.update(b)
    return h.hexdigest()


def meta(repo):
    info = api.repo_info(repo, repo_type="dataset", files_metadata=True)
    return {s.rfilename: (s.size, bool(s.lfs), s.blob_id) for s in info.siblings}


def get(path):
    for attempt in range(10):
        try:
            return hf_hub_download(TARGET, path, repo_type="dataset")
        except HfHubHTTPError as e:
            if getattr(getattr(e, "response", None), "status_code", None) == 429:
                time.sleep(60); continue
            raise
    raise RuntimeError("429-limited: " + path)


tgt = meta(TARGET)
checked = ok = 0
bad = []
for path, suffix in sorted(MAP.items()):
    src = f"{OWNER}/{suffix}"
    smap = meta(src)
    n = 0
    for f, (ssz, slfs, sblob) in smap.items():
        if f == ".gitattributes" or f.startswith(".cache"):
            continue
        tf = f"{path}/{f}"
        tsz, tlfs, tblob = tgt.get(tf, (None, None, None))
        if tsz is None:
            bad.append(("MISSING", tf)); continue
        if slfs and tlfs:
            continue  # both LFS: already sha256-verified by validate_migration_bytes
        if (not slfs) and (not tlfs):
            continue  # both git blobs: blob_id already compared
        # mixed: source git-blob vs target LFS -> download target, git-sha1, compare to source blob_id
        checked += 1; n += 1
        p = get(tf)
        gs = git_sha1(open(p, "rb").read())
        if gs == sblob:
            ok += 1
        else:
            bad.append(("HASHDIFF", tf))
    print(f"  {path}: {n} mixed files checked (running ok={ok}/{checked})", flush=True)

print(f"\nEXHAUSTIVE mixed-file content check: {ok}/{checked} byte-identical (git-sha1 == source blob_id)")
if bad:
    print(f"FAIL: {len(bad)} problems")
    for k, f in bad[:20]:
        print(f"   {k} {f}")
    sys.exit(1)
print("PASS: every mixed-storage file is byte-identical to its source. Combined with the")
print("      15002 hash-identical files, ALL source content is proven present in the target.")
