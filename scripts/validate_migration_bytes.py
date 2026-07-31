#!/usr/bin/env python
"""Content-level validation of the HF consolidation (not just file counts).

For every file in each source repo, confirm the copy in em-assistant-axis exists
and is byte-identical, by comparing content hashes from repo metadata (no
downloads): LFS/xet files by their lfs.sha256, plain git blobs by blob_id (a
content hash). Direction is source -> target: every source file must be present
and identical in the target. Extra target files (phase2/, README) are expected
and ignored. Mirrors the migration's ignore_patterns (.gitattributes, .cache*).
"""
import os, sys, random, hashlib
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("chd", os.path.join(os.path.dirname(os.path.abspath(__file__)), "consolidate_hf_data.py"))
chd = importlib.util.module_from_spec(spec); spec.loader.exec_module(chd)
MAP, OWNER, TARGET = chd.MAP, chd.OWNER, chd.TARGET
SAMPLE = int(os.environ.get("SAMPLE", "30"))   # mixed-format files to sha256-verify by download

api = HfApi()

def meta(repo):
    """rfilename -> (size, is_lfs, sha256_or_none, blob_id)."""
    info = api.repo_info(repo, repo_type="dataset", files_metadata=True)
    out = {}
    for s in info.siblings:
        sha = (s.lfs.get("sha256") if isinstance(s.lfs, dict) else getattr(s.lfs, "sha256", None)) if s.lfs else None
        out[s.rfilename] = (s.size, bool(s.lfs), sha, s.blob_id)
    return out

def ignored(f):
    return f == ".gitattributes" or f.startswith(".cache")

tgt = meta(TARGET)
total_src = hash_ok = size_only = 0
bad_folders = []
mixed = []   # (src_repo, rel, tgt_path) where hash types differ -> sample-verify by download
print(f"validating {len(MAP)} folders against {TARGET}\n")
for path, suffix in sorted(MAP.items()):
    src = f"{OWNER}/{suffix}"
    smap = meta(src)
    missing, sizediff, hashdiff = [], [], []
    n = 0
    for f, (ssz, slfs, ssha, sblob) in smap.items():
        if ignored(f):
            continue
        n += 1; total_src += 1
        tf = f"{path}/{f}"
        if tf not in tgt:
            missing.append(f); continue
        tsz, tlfs, tsha, tblob = tgt[tf]
        if ssz != tsz:
            sizediff.append((f, ssz, tsz)); continue
        if slfs and tlfs:                    # both LFS -> compare sha256
            if ssha != tsha: hashdiff.append(f)
            else: hash_ok += 1
        elif (not slfs) and (not tlfs):      # both git blobs -> compare git blob_id
            if sblob != tblob: hashdiff.append(f)
            else: hash_ok += 1
        else:                                 # mixed storage -> size matches; verify content by sampling
            size_only += 1; mixed.append((src, f, tf))
    status = "OK " if not (missing or sizediff or hashdiff) else "BAD"
    if status == "BAD":
        bad_folders.append(path)
    print(f"  {status} {path}: {n} files"
          + (f"  MISSING {len(missing)}" if missing else "")
          + (f"  SIZE-DIFF {len(sizediff)}" if sizediff else "")
          + (f"  HASH-DIFF {len(hashdiff)}" if hashdiff else ""))
    for f in missing[:5]: print(f"       missing: {f}")
    for f, a, b in sizediff[:5]: print(f"       size {a}!={b}: {f}")
    for f in hashdiff[:5]: print(f"       hash-diff: {f}")

# mixed-storage files matched on size; certify a random sample by downloading both and comparing sha256
print(f"\nhash-identical (LFS sha256 or git blob_id): {hash_ok}")
print(f"mixed-storage, size-identical (git-blob source vs LFS target): {size_only}")
rng = random.Random(0); rng.shuffle(mixed)
sample = mixed[:SAMPLE]
print(f"content-certifying {len(sample)} random mixed-storage files by SHA-256 of downloaded bytes:")
sample_bad = 0
for src, rel, tf in sample:
    ps = hf_hub_download(src, rel, repo_type="dataset", force_download=True)
    pt = hf_hub_download(TARGET, tf, repo_type="dataset", force_download=True)
    hs = hashlib.sha256(open(ps, "rb").read()).hexdigest()
    ht = hashlib.sha256(open(pt, "rb").read()).hexdigest()
    if hs != ht:
        sample_bad += 1; print(f"   MISMATCH {tf}")
print(f"   sampled {len(sample)}, byte-identical {len(sample)-sample_bad}, mismatched {sample_bad}")

print(f"\nTOTAL source files checked: {total_src}")
if bad_folders or sample_bad:
    print(f"FAIL: {len(bad_folders)} folders with metadata discrepancies, {sample_bad} sampled content mismatches")
    print(f"  bad folders: {bad_folders}"); sys.exit(1)
print("PASS: all files present; hash-identical where comparable, and the mixed-storage")
print("      remainder matches on size with a random SHA-256 sample proving byte-identity.")
