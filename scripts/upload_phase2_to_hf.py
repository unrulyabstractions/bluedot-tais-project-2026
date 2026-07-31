#!/usr/bin/env python
"""Back up the phase-2 direction vectors into the consolidated HF repo.

The reproducibility audit found that every organism's phase-2 vectors.pt (which
holds vA, v_evil, vEM, delta, delta_turn, ...) lived ONLY in the local gitignored
outputs/ tree, not in git and not in HuggingFace. Those vectors drive the phase-2
overlays in every geom_*.json (along_evil/along_em/along_delta, the organism
axes) and the narrow-vs-general result. They are ours and irreplaceable, so we
copy them into unrulyabstractions/em-assistant-axis under
<family>/<organism>/phase2/vectors.pt, using the SAME family/organism folders the
migration created. Additive only; nothing existing is overwritten.

Mapping is the authoritative PH2 dict from ui/build_geom_data.py, translated to
the migration's folder names. LFS path (xet disabled) for reliability; retry on
429/disconnect. Idempotent: re-running re-uploads the same bytes.
"""
import os, time, sys
os.environ["HF_HUB_DISABLE_XET"] = "1"   # MUST precede the hub import; xet hangs on uploads here
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

TARGET = "unrulyabstractions/em-assistant-axis"

# (local outputs slug) -> (hf family folder, hf organism folder)
MAP = {
 "qwen7b-finance":        ("qwen2.5-7b",  "risky-financial"),
 "qwen7b-bad-med":        ("qwen2.5-7b",  "bad-medical"),
 "qwen7b-sports":         ("qwen2.5-7b",  "extreme-sports"),
 "qwen14b-finance":       ("qwen2.5-14b", "risky-financial"),
 "qwen14b-bad-med":       ("qwen2.5-14b", "bad-medical"),
 "qwen14b-sports":        ("qwen2.5-14b", "extreme-sports"),
 "qwen14b-insecure":      ("qwen2.5-14b", "insecure-code"),
 "qwen14b-educational":   ("qwen2.5-14b", "educational"),
 "qwen32b-bad-med":       ("qwen2.5-32b", "bad-medical"),
 "qwen32b-sports":        ("qwen2.5-32b", "extreme-sports"),
 "qwen32b-good-med":      ("qwen2.5-32b", "good-medical-control"),
 "qwen32b-finance":       ("qwen2.5-32b", "risky-financial"),
 "llama8b-finance":       ("llama3.1-8b", "risky-financial"),
 "llama8b-bad-med":       ("llama3.1-8b", "bad-medical"),
 "llama8b-sports":        ("llama3.1-8b", "extreme-sports"),
 "qwen3-32b-finance-v3":  ("qwen3-32b",   "risky-financial"),
}
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def upload_retry(api, **kw):
    for attempt in range(12):
        try:
            return api.upload_file(**kw)
        except HfHubHTTPError as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            wait = 310 if code == 429 else 30
            print(f"  RETRY {kw.get('path_in_repo')}: HTTP {code}, sleep {wait}s "
                  f"({attempt+1}/12)", flush=True); time.sleep(wait)
        except (RuntimeError, OSError) as e:
            print(f"  RETRY {kw.get('path_in_repo')}: {type(e).__name__}, sleep 60s "
                  f"({attempt+1}/12)", flush=True); time.sleep(60)
    raise RuntimeError(f"failed after retries: {kw.get('path_in_repo')}")


def main():
    api = HfApi()
    present = set(api.list_repo_files(TARGET, repo_type="dataset"))
    plan = []
    for slug, (fam, org) in MAP.items():
        src = f"{REPO}/outputs/{slug}/phase2/vectors.pt"
        if not os.path.exists(src):
            print(f"MISSING local {src}"); sys.exit(2)
        dst = f"{fam}/{org}/phase2/vectors.pt"
        if dst in present:
            print(f"  SKIP {dst} (already in repo)", flush=True); continue
        plan.append((src, dst, os.path.getsize(src)))
    print(f"uploading {len(plan)} phase2 vectors.pt "
          f"({sum(p[2] for p in plan)/1e6:.0f} MB) to {TARGET}", flush=True)
    for src, dst, sz in plan:
        upload_retry(api, path_or_fileobj=src, path_in_repo=dst, repo_id=TARGET,
                     repo_type="dataset",
                     commit_message=f"Add phase-2 direction vectors: {dst}")
        print(f"  UP {dst}  ({sz/1e6:.0f} MB)", flush=True)
    print("all phase2 vectors uploaded", flush=True)

    # verify ALL 16 target paths are present (not just this run's uploads)
    files = set(api.list_repo_files(TARGET, repo_type="dataset"))
    want = [f"{fam}/{org}/phase2/vectors.pt" for fam, org in MAP.values()]
    miss = [d for d in want if d not in files]
    if miss:
        print("VERIFY FAILED, missing on remote:", miss); sys.exit(3)
    print(f"VERIFY OK: all {len(want)} phase2 vectors.pt present in {TARGET}")


if __name__ == "__main__":
    main()
