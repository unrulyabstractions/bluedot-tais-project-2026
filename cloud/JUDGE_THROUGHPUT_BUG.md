# The judge is barrier-bound, not rate-limited

Found 2026-07-28 while diagnosing an eight-hour slowdown on the two Gemma-3-12B runs.

## What we observed

Judge throughput on both boxes decayed monotonically from about 80 s/role to about 270 s/role
over roughly two and a half hours. Across eight sweeps we proposed and discarded three
explanations: a shared account rate cap, a single slow role, and short-period oscillation. All
three were wrong.

## What we measured

We measured from inside the box rather than guessing.

| check | result | rules out |
|---|---|---|
| `uptime`, 256 cores | load average 1.93 | local CPU contention |
| judge RSS over 3.5h | 693 MB then 691 MB | memory leak |
| `df -h /` | flat at 31% | disk pressure |
| `PUSHED_PARTIAL` timestamps | exactly 5 min apart, 12 cycles | periodic HF upload interference |
| `429` count in log | frozen at 88 (badmed) and 1284 (base) | retry backoff |
| 3 timed `chat/completions` calls | 0.58 s, 0.75 s, 3.40 s | slow API on average |
| `x-ratelimit-remaining-requests` | **29999 of 30000** | account rate limiting |
| `x-ratelimit-remaining-tokens` | **149999997 of 150000000** | token rate limiting |

The account had essentially its entire per-minute budget free at the moment the judge was
supposedly saturating it. The judge was achieving roughly 4 requests per second against a
configured 200 and a permitted 500.

## The cause

`call_judge_batch` in `third_party/assistant-axis/assistant_axis/judge.py` splits a role's 1200
prompts into chunks of `batch_size` and waits for each chunk to finish completely before
starting the next one.

```python
for i in range(0, len(prompts), batch_size):
    batch = prompts[i:i + batch_size]
    tasks = [call_judge_single(...) for prompt in batch]
    batch_results = await asyncio.gather(*tasks, return_exceptions=True)   # <-- barrier
    results.extend(processed)
```

With `--batch_size 100` and 1200 prompts, every role crosses **12 sequential barriers**. A
barrier costs the time of its slowest member, so role time is

    12 x max(latency of 100 concurrent calls)

not

    1200 / concurrency.

`call_judge_single` has no explicit retry, but the `AsyncOpenAI` client retries internally with
exponential backoff on 429 and 5xx. One request that retries twice takes tens of seconds and
holds all 99 of its siblings hostage. Median latency stays under a second the whole time, which
is exactly why the API looked healthy in every check we ran.

**This is why the slowdown tracked API tail latency and ignored API mean latency.** A barrier is
sensitive to the maximum, and the maximum of 100 samples moves even when the median does not.

## The fix

Replace the chunk barrier with a semaphore-bounded stream, so a straggler blocks one slot rather
than the whole chunk.

```python
sem = asyncio.Semaphore(concurrency)
async def one(p):
    async with sem:
        return await call_judge_single(client, p, model, max_tokens, rate_limiter)
results = await asyncio.gather(*(one(p) for p in prompts), return_exceptions=True)
```

At 100 in flight and a sub-second median, a role should take roughly 20 seconds instead of 270.
That is over a **10x speedup**, and it needs no Batch API and no new rate limits.

## Relationship to the Batch API plan

The Batch API is still worth doing for the 50% discount and the separate limits. It is no longer
the main lever. The barrier is a one-line-shaped bug in our own call path, and fixing it is
cheaper and faster than migrating the judge.

## Not applied mid-run

We did not patch this on the two live boxes. Both were past 75% of judging, scores checkpoint
per role, and a botched judge restart risks forward progress on runs whose activations exist
nowhere else. Apply it before the next judge run, not during one.
