# Where did the extra 0.81 seconds appear?

In the small-graphs trial, the wait for the first visible token increased in all
six pairs. **The extra wait showed up after the client received HTTP response
headers.** At the ranks defining TTFT p99, the change before headers was between
**-2.080 and +0.692 ms**; after headers it was **+617.024 to +1,125.424 ms**.
That locates the delay on the client's clock. It does **not** locate it in a
scheduler, a CUDA Graph replay or a kernel.

## What we measured

The [original performance gate](paired-gate.md#third-trial-smaller-cuda-graph-capture-sizes)
compared the default graph capture sizes (A) with `[1,2,4,8]` (B) at a 2048-token
budget. Its **+808.27 ms** median paired effect and relative **pass** at a +2,000 ms
margin are unchanged. This is a retrospective diagnostic on the same 12 sealed
untraced runs, not another GPU experiment or a new release criterion.

| Pair | Launch to headers: B - A (ms) | Headers to first visible token: B - A (ms) | Total TTFT p99: B - A (ms) |
|---:|---:|---:|---:|
| 1 | -2.080 | +1,125.424 | +1,123.344 |
| 2 | -0.538 | +735.157 | +734.620 |
| 3 | +0.692 | +617.024 | +617.716 |
| 4 | -0.384 | +1,036.763 | +1,036.378 |
| 5 | +0.454 | +873.014 | +873.468 |
| 6 | -0.218 | +743.292 | +743.074 |

The two component differences add to the total **within each pair before rounding**.
Medians of those two columns need not add to the gate's median. [CSV with both arms
and all six differences](results/small-graphs-ttft-phases-2026-11-30.csv).

## Reproduce from a verified export (no GPU)

Set `TRIAL` to the completed export's `trial` directory and `AB_PLAN_SHA` to the
**`ab_plan_sha256` value saved independently at preparation**. This is the canonical
AB plan digest, not a hash of the enclosing JSON file and not A's correctness plan.
For small-graphs keep
the bound startup logs as well as the per-slot runs, request records and seals.

```bash
slogate ab phases "$TRIAL/ab" --plan-sha256 "$AB_PLAN_SHA"
slogate ab phases "$TRIAL/ab" --plan-sha256 "$AB_PLAN_SHA" --format csv
```

Both commands write only to stdout (errors to stderr); they never contact a server or
write into the input directory. JSON includes the source gate's verdict and estimate
with its original block grouping; the diagnostic rows always describe individual pairs.
CSV contains only aggregate milliseconds per pair, rounded to three decimal places.
Exit **0** means the diagnostic was produced, not that B was faster or passed. A
complete, healthy trial can be diagnosed even when latency failed the gate or its
interval was inconclusive. Exit **4** means no split is available (incomplete/invalid
evidence, failed requests or missing/unordered timestamps); **1** means an input or
plan error. No partial comparison is printed.

For a human summary alongside the verdict, use
`slogate ab report "$TRIAL/ab" --explain --plan-sha256 "$AB_PLAN_SHA"` on a **working
copy**. This verifies the seals once and writes the usual `gate.json` plus an explained
`gate.md`; the same Markdown goes to stdout. Unlike `ab phases`, the exit status is the
**performance verdict**, even when the client timing split is unavailable. A supplied
plan digest that does not match is an input error, not a verdict for the requested trial.
Without `--plan-sha256`, `report --explain` describes the locally sealed plan, just as
plain `report` does. The Decision line states whether the plan matched a supplied
digest; that identifies a plan, not who collected its runs. The Location line gives
each phase's observed B-minus-A range and counts across pairs at the displayed
0.01 ms precision. Opposing shifts stay visible even if their sum is near zero.
Standalone `ab phases` still requires the separately retained pin.

## Why not add the two p99s?

One request can wait for headers while another spends most of its time waiting for
content. Computing p99 separately for each phase would combine different tail
requests. Instead:

1. For each request, use **one client clock**: launch to receipt of response headers,
   then headers to the first streamed chunk with visible content. The [replay
   client](../src/slogate/replay.py) defines TTFT as `first_token_s - launched_s`;
   a late launch relative to the offered schedule is a separate fidelity check.
2. Sort each run's requests by **total TTFT**. Use the same linear interpolation as
   the gate for both phases. With 787 requests the one-based ranks are 779 and 780,
   weighted 86% and 14%. If total TTFTs tie at a selected rank, use the mean split
   across that tied group; no individual request is privileged. These are components
   **at the total's p99**, not independent phase percentiles.
3. Subtract A from B within each preassigned run pair. A and B can have different
   requests at their respective p99 ranks. Check each arm's sum and the two **signed**
   differences against the verified total. No records are excluded to make this work.

## What to check in a separate trace

A client timing split alone never qualifies a traced comparison. Check instrumentation
overhead on **both** configurations before comparing traced measurements.

Response headers are an HTTP boundary, **not** a server-admission event. The periodic
server logs show substantial queueing in both arms: there were 15 snapshots per slot,
and the largest sampled waiting count per slot ranged from **595 to 611**. Those counts do not measure queue
time for the requests at p99. Startup capture counts likewise do not tell us the graph
mode of any measured step. There is no per-step worker/CUDA trace in these gate samples.

| Question for the next diagnostic | Observation that would distinguish it |
|---|---|
| Did requests wait longer before their first scheduled step? | Capture queue-depth samples and changes in vLLM's [queue-time and prefill histograms](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/metrics/loggers.py#L852-L879) over the measured window. To claim a contribution for a particular request, also join its arrival, first scheduling and first output events; aggregate histograms alone cannot do that. |
| For comparable work, did B use a different execution path or take longer per step? | On both arms log scheduled tokens/requests, padded size, **observed** graph mode, host step duration and ready CUDA events. Compare like-sized steps, especially above 8 tokens. A shift in both mode and duration would support further worker investigation; it would not, by itself, explain the full client delay. If dispatch is unchanged, do not call it a graph miss. |
| Could the difference be between engine output and client receipt? | If queue and matched-step evidence do not account for it, align the first engine output, frontend flush and first visible client chunk on a verified clock. Without that join, leave this part unresolved. |

Run such diagnostics only with a **separately approved** GPU/time window, in fresh
directories. Keep the model, workload, runtime settings and warmup matched. First
compare instrumented and uninstrumented runs of the **same configuration** to check
observer overhead. Validate the clock alignment and any private request-ID mapping;
the existing worker scheduling hash alone does not link a client request to a server
event. Exclude warmup from the analysis, report
missing modes/events or joins as unknown, and never pool traced timings with this
untraced scorecard. The [worker trace contract](../scripts/gpu/README.md#separate-diagnostic-rerun-not-e0)
explains why host step and current-stream CUDA elapsed time are not kernel busy time.
