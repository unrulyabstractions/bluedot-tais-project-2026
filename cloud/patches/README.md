# Patches applied to the cloned upstream pipeline

`cloud/onstart_organism_axis.sh` runs
`git clone --depth 1 https://github.com/safety-research/assistant-axis aa`,
so anything fixed locally under `third_party/` (which is gitignored) never reaches the box.
Files here are copied over the clone by the onstart script, and the log records that it happened.

## judge.py

Replaces `call_judge_batch`. Upstream chunks a role's 1200 prompts by `batch_size` and
`asyncio.gather`s each chunk **to completion** before starting the next. That barrier makes a
role cost `n_chunks x max(latency of a chunk)` instead of `n_prompts / concurrency`. With the
OpenAI client retrying internally on 429/5xx, one unlucky request holds its 99 siblings hostage.

Measured on the Gemma runs: ~4 requests/second sustained while the account reported
**29999 of 30000 requests free**, i.e. the bottleneck was ours, not the API's.
Full writeup in `cloud/JUDGE_THROUGHPUT_BUG.md`.

The replacement keeps the same concurrency ceiling with a semaphore, so a straggler blocks one
slot rather than the whole chunk.

**Contract verified before shipping** (300 prompts, one 0.40s straggler, one raising call):
result count unchanged, **order preserved**, exceptions still map to `None` at the right index,
in-flight count capped at exactly `batch_size`, and the straggler overlapped instead of
serialising.
