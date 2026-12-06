# Paired TTFT gate: one decision, one primary metric

This first increment compares **configuration changes** on one host. Its primary metric is
the run-level p99 time to first *visible* token (TTFT). A supplied margin is the increase
worth blocking, in milliseconds; it is not the noise floor or a user-facing SLO.
Performance and output correctness are separate checks. A performance pass alone is not
permission to deploy.

## Try a known answer without a GPU

From an installed dev checkout, use a **new** output directory:

```bash
PYTHONPATH=src python scripts/paired_demo.py --out runs/week3-controls
```

The script freezes all plans before collecting data. A has a fake 25 ms first-token delay.
B either has the same profile or a fake 85 ms delay. The same 25 arrivals, output lengths,
warmup and 50 ms client-fidelity checks are used throughout. The **10 ms margin is for this
teaching fixture only**. Each arm uses a localhost endpoint; no language model is invoked.

| Control | What should happen | Reason |
|---|---|---|
| Six A/A pairs | Relative pass if the entire interval is below +10 ms | No change |
| Six delayed B pairs | Fail if the entire interval is above +10 ms | Known +60 ms server setting |
| Only two predeclared pairs | Inconclusive | Too few independent observations for the interval |
| Deliberately use A's endpoint for a B pinned to a different profile | Invalid measurement | A label is not proof of which build ran |

These are **expectations**, not hardcoded verdicts. Inspect `scorecard.json` and each
experiment's `gate.json` / `gate.md`. If the client falls behind or the observations are
noisy, keep the actual outcome. Do not rerun until a control passes.

The [local control measurements](results/week3-cpu-pairs-2026-11-23.csv) contain every
preassigned pair, including the deliberately wrong arm. Values are rounded only for display.
Replay a saved experiment with `slogate ab report DIRECTORY` without contacting any server.
Add `--explain` to show the performance decision, the client-observed TTFT split, and
the limit of what those timestamps can explain in `gate.md` and stdout. This does not
change `gate.json` or the verdict's exit code. Use a working copy; to verify that it
is the intended trial, supply `--plan-sha256` with the digest retained at preparation.

### CPU CI acceptance

The [two-control CI example](../README.md#cpu-ci-example) uses the same seeded workload,
six A/B pairs per control, one warmup per run and the unchanged 50 ms client-fidelity
limits. It freezes both plans and writes their digests to `plan-pins.json` **before**
starting either local server. `--out` must not exist. It never retries or drops a pair.
Unlike the historical four-control fixture, the CI example enables `TCP_NODELAY`
on **both** Linux loopback servers. It makes the injected wait easier to observe:
small SSE frames should not wait on the server for an acknowledgement of a prior
frame. This changes the demo transport, not slogate's gate or fidelity limits.

| Control | Actual product report required | Additional demo check |
|---|---|---|
| `unchanged` | Exit 0, relative pass | The phase split is available for all six pairs. A pass is not a claim of zero noise. |
| `delayed` | Exit 2, relative regression, no request failures or absolute ceiling | In **each** pair, B−A from headers to first visible token must exceed +10 ms and the absolute launch-to-headers change must be below 10 ms. |

The second check is specific to a **known injection**: the fake engine sends its initial
empty content chunk before waiting 85 ms instead of 25 ms. It does not change either
product verdict or require the client to measure exactly 60 ms. A noisy machine can
miss this stricter timing check or produce invalid/inconclusive evidence; the harness
fails and retains the actual reports. Do not rerun a control to manufacture the expected answer.

**What happened in two local clean checkouts (not GitHub-hosted runs):** each used a
fresh non-editable install, 24 loopback replays and 600/600 successful requests. Both
trials are shown; their samples were not pooled. Intervals and ranges below are in ms.

| CI fixture transport | Unchanged TTFT p99 interval / exit | Delayed TTFT p99 interval / exit | Delayed: headers to first token, six paired changes |
|---|---|---|---|
| Initial pre-bound socket | [−2.05, +19.58] / 4 (inconclusive) | [+34.77, +43.61] / 2 (regression) | +39.26 to +43.33 |
| Explicit `TCP_NODELAY` on both servers | [−0.13, +0.78] / 0 (pass) | [+52.37, +60.73] / 2 (regression) | +59.36 to +60.52 |

The first demo correctly returned nonzero. A separate socket probe observed `TCP_NODELAY`
off on Uvicorn's accepted connection and on with the explicit option. We specified **one**
new fixture trial in advance, changing only that server transport and keeping both the
10 ms and 50 ms limits. The probe verifies the socket option, not the cause of every
old timing spike. The new delayed control's pre-header range was −7.90 to +1.02 ms:
a busier host can still miss the teaching check. The older four-control demo above
continues to use the original transport.

To inspect a completed example, read `unchanged/gate.md` and `delayed/gate.md`. To
recompute a case, run `slogate ab report DIRECTORY --explain --plan-sha256 DIGEST` on
a working copy, using that case's entry from `plan-pins.json`. The four-control
`--report-only` command refuses to overwrite the CI example's actual-exit scorecard.

`scorecard.json` belongs to the teaching harness, not the release gate. A real
deployment job must propagate **the report process's exit**; never use `|| true` or
treat every exit 2 as an expected regression. The manual job displays a `gate.md`
only when its bytes match the complete explained report printed by that attempt's CLI
and its receipt matches the case's saved plan digest. An unmatched control can still
have a valid report; an error, missing receipt or changed file is shown as
unavailable/unverified instead. For example, in a deployment job's GitHub Actions
Bash step (on a working copy and with the digest retained at preparation):

```bash
slogate ab report "$EXPERIMENT" --explain --plan-sha256 "$AB_PLAN_SHA" >> "$GITHUB_STEP_SUMMARY"
```

## Choose a service policy

Start with the user's wait, not with a convenient benchmark result. A policy should say
**which requests count, where the clock starts and stops, what fraction must succeed
within the limit, and over what period**. For example: “Across a rolling 28 days, at
least 99% of interactive chat requests display their first nonempty text within 1 s of
submission.” Errors, timeouts and requests that never display text are not good events.
This is an illustration, not a promise made by slogate.

Choose the limit with the service owner using user expectations, abandonment or an
existing commitment; check feasibility at representative peak traffic and prompt
lengths with the hardware budget. If those inputs are missing, measure a baseline
and leave the production objective unset. Do not pick the limit after seeing B.

Freeze two independent decisions at `ab init`:

| Option | Question it answers |
|---|---|
| `--margin-ms` | How much **additional** TTFT p99 would justify blocking B? Compare the paired B−A interval with this margin, not just its midpoint. |
| `--candidate-ceiling-ms` (optional) | How large may **B's own** TTFT p99 be in any valid candidate run? After a complete, healthy comparison, one run **above** the ceiling fails this check; equality alone does not. |

The [1.2 s CPU example](../README.md#no-regression-does-not-mean-fast-enough) tests a
**loopback API** policy: it sets `--margin-ms 10 --candidate-ceiling-ms 1000`. A real
browser objective also includes the network and rendering. Budget for those costs
before choosing an API ceiling, and track the full request population online. Six
paired replays can catch a release problem; they do not prove 28-day SLO compliance.

## Collect a comparison

```bash
slogate ab init --kind fake --workload "$WORKLOAD" \
  --baseline "$A_VERSION_JSON" --candidate "$B_VERSION_JSON" \
  --pairs 6 --block-pairs 1 --warmup-requests 1 --margin-ms 10 --out "$EXPERIMENT"

# Record one slot at a time, in the frozen order: A1, B1, A2, B2, ...
slogate ab record "$EXPERIMENT" --arm A --base-url "$A_URL" --workload "$WORKLOAD"
slogate ab record "$EXPERIMENT" --arm B --base-url "$B_URL" --workload "$WORKLOAD"
# After recording all the planned slots:
slogate ab report "$EXPERIMENT"
```

For fake engines, the pin files are the complete expected `/version` JSON documents,
including the full profile. The plan, each run and its compressed request records have
content digests. Nonoverlapping run times, ordered request IDs/arrival schedules, model,
client/transport, output lengths and host identity must agree. An unchanged profile is
allowed for A/A. Otherwise one setting may differ. Old `slogate aa` results are **not**
silently paired after the fact. Seals catch accidental mix-ups, not a malicious operator
rewriting the entire experiment.

`ab report` recomputes the primary metric from the request records. The independent unit
is a full pair, never a request, a token or a within-run time slice. For each pair the
effect is **B p99 minus A p99**. `--block-pairs K` averages each consecutive group of K
preassigned effects first; groups must divide the plan exactly. The estimate is the
**median** of these block means, with a conservative, two-sided, order-statistic interval
of at least 95% nominal coverage under independent blocks. Six blocks are the smallest
number with finite bounds here. The estimand differs from the *mean*-based E0 MDE estimate.
Choose block size and sample count before collection. Blocking is not proof of
independence, and fixed AB order does not remove systematic within-pair time trends.

| Exit (`ab report`) | Interpretation |
|---|---|
| 0 | Performance pass: upper bound strictly below the margin; any configured absolute ceiling also passed |
| 2 | Relative regression, a candidate request failure, or a breached absolute ceiling; see the separate fields for which |
| 3 | Invalid evidence: e.g. load-fidelity failure, reference request failure, wrong arm/host, modified or overlapping runs |
| 4 | Inconclusive: unfinished plan, insufficient independent blocks, or interval touching/crossing the margin |
| 1 | Usage, plan or I/O error |

Each attempted slot remains on disk, including invalid measurements. A reserved slot
without a completed seal is invalid, even if the wrapper stopped before creating its
capture directory. Previewing a slot does not reserve it. If collection stopped before
starting the remaining slots and all collected evidence is valid, the experiment is
inconclusive; any observed candidate request failures are still visible per slot. A
complete plan with a candidate request failure fails. There are no post hoc exclusions,
early statistical decisions or replacement samples. Set `--candidate-ceiling-ms` **at
init** to also check an absolute per-run TTFT p99 requirement on B. Without a supplied
ceiling the absolute SLO is `not_configured`.
The [correctness command](correctness.md) checks different evidence; volume of streamed
tokens is not a substitute for actual token IDs or scores on matched prefixes.

## Statistical sanity check (not GPU calibration)

```bash
PYTHONPATH=src python scripts/calibrate_paired.py --seed 20261123 --trials 2000 --e0
```

This separate simulation uses 12 pairs, Gaussian noise with a 100 ms standard deviation
and a **100 ms toy margin**, not the 10 ms teaching margin above. The boundary case sets the
true effect exactly to the margin: reporting a regression is then a false alarm.

| Model | A/A false alarms | False alarms at the margin | Detected +300 ms effect |
|---|---:|---:|---:|
| Independent pairs | 0/2,000 | 43/2,000 | 1,996/2,000 |
| Pairs correlated in predeclared two-pair blocks | 0/2,000 | 36/2,000 | 1,760/2,000 |
| Same correlated draws, incorrectly treated as independent | 2/2,000 | 136/2,000 | 1,990/2,000 |

Ignoring the known correlation made the interval narrower but pushed false alarms at the
boundary to 6.8%. The script prints per-row Wilson limits for sampling error. `--e0`
resamples the six published run p99s with replacement; it does **not** preserve temporal
dependence and is not a held-out trial. Neither result certifies a production false-alarm
rate or the proposed 80% detection-power target at the E0 MDE.

## Pinned vLLM trials

```bash
PYTHONPATH=src python scripts/week3_candidates.py --out runs/week3-candidates
```

The generator shows the [E0 launch](../configs/sut/vllm-0.30.0_qwen3-4b-instruct-2507_rtx4090.json)
and three **separate** one-change candidates. It does not start engines or spend GPU time.
For the reference trials use the dedicated `prepare` command below each trial, not a
generic `ab init`: in particular the small-graphs preparer also pins the startup checks.

| Candidate | Only change from E0 | Status |
|---|---|---|
| `eager` | add `--enforce-eager` at the original 2048 budget | [Measured: 6/6 pairs, relative TTFT pass](#second-trial-eager-execution) |
| `small-graphs` | set `--compilation-config '{"cudagraph_capture_sizes":[1,2,4,8]}'` | [Measured: 6/6 pairs, relative TTFT pass](#third-trial-smaller-cuda-graph-capture-sizes) |
| `small-budget` | set `--max-num-batched-tokens` from 2048 to 512 | [Measured: 6/6 pairs, relative TTFT pass](#first-real-trial-small-budget) |

These flags may worsen a chosen metric, improve it, or have no material effect. They are
not three detected GPU regressions. Option names were checked against [vLLM v0.30.0
arguments](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/engine/arg_utils.py)
and its [compilation config](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/compilation.py)
on 2026-11-23.

GPU lifecycle is **not** automated by this CLI. Run exactly one untraced reference service
at a time on the same physical device/loopback port, using the pinned `python -m
vllm.entrypoints.openai.api_server` command. For each slot, record with `--server-pid PID
--sut-info FILE --api-key-env ENV_NAME` on the SUT host. Supply a fresh manifest generated
by `scripts/gpu/collect_host.py`, not one copied from E0. On Linux the collector checks
the shared loopback namespace, listener ownership, process start identity, exact launch
flags, GPU fingerprint and driver
before and after the run; unrecognizable process titles, proxies, inaccessible procfs, or
missing evidence are not substitutes for these checks. Remote/tunneled endpoints,
multi-GPU, engine upgrades, power calibration and real token/logprob collection are not
qualified by the CPU demo.

### First real trial: small budget

**What changed.** In [vLLM v0.30.0's scheduler config](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/scheduler.py),
`max_num_batched_tokens` limits the tokens processed **across sequences in a single
iteration**. This [pinned configuration](../configs/sut/vllm-0.30.0_qwen3-4b-instruct-2507_rtx4090.json)
uses chunked prefill with no speculative decoding. A used `2048`; B changed that one
performance flag to `512`, a quarter of A's budget. The separate `max_num_seqs=32`,
`max_model_len=8192` and performance workload's `max_tokens=128` did not change.
These are vLLM settings and workload limits; slogate did not modify the scheduler or kernels.

For example, suppose 16 ongoing sequences each need one decode token this step, with
room for a new sequence and sufficient KV cache. After scheduling those 16 tokens, A
has at most `2048 - 16 = 2032` tokens left for prompt work; B has `512 - 16 = 496`.
An uncached 1,200-token prompt **could** fit in one A step, but must span at least three
B steps. This is a budget example, not a trace of an observed step. It illustrates the
[chunked-prefill trade-off](https://github.com/vllm-project/vllm/blob/v0.30.0/docs/configuration/optimization.md#chunked-prefill):
larger chunks can finish incoming prompts sooner; smaller chunks can leave ongoing
decodes waiting less between outputs.

**Decision fixed before collection.** Would B increase run-level TTFT p99 by at least
2,000 ms on this heavily queued workload? TTFT was the only performance gate. The
plan called for six fresh pairs in fixed A1/B1 through A6/B6 order, one pair per
statistical block and two warmup requests per run. No absolute latency SLO was set.

**What was measured (2026-11-25 UTC).** On the same RTX 4090 and pinned Qwen3/vLLM
build, the client scheduled 787 requests over 30 seconds each run, then waited for all
responses. All 12 runs passed the original 50 ms client-fidelity checks; 9,444/9,444
requests completed. No worker trace was enabled, no old E0 run was substituted, and no
pair was excluded.

- **Primary verdict:** B had a longer p99 wait for the first token in every pair. The
  median of the six paired TTFT p99 differences was **+1,039.38 ms**, with a two-sided sign interval of
  **[+960.42, +1,207.35] ms** (96.875% nominal coverage assuming independent pairs).
  Its upper bound was below the **+2,000 ms** practical margin frozen before B: **pass**.
  This is neither equality nor an absolute serving SLO. Fixed A-before-B order cannot
  rule out a time-order effect.
- **Secondary trade-off:** comparing the medians of each arm's six run p99s, TPOT went
  from **53.34 to 50.63 ms/token** and visible ITL from **152.45 to 58.82 ms**. These were
  not gate criteria. On 178 A streams and 159 B streams, visible token counts differed
  from final usage; ITL is client-observed, not an exact GPU timestamp for every token.
  No step or kernel was timed to establish the cause.
- **Separate [correctness check](correctness.md#native-vllm-collection-for-the-small-budget-trial):**
  A and B produced identical native token IDs for all four frozen cases (24 output tokens
  each), including a 2,081-token prompt. Running each case alone or in a reverse-order
  batch also gave identical IDs within each arm. This covers the suite, not all prompts.

[Per-pair data (CSV, milliseconds)](results/small-budget-2026-11-25.csv). Paired differences
are calculated before rounding; the median paired difference need not equal the difference
of the two arm medians. Trial source: [`e9a8c0f`](https://github.com/dlinlabs/slogate/commit/e9a8c0fbdea56002c1299ffdf4533c8dba6dc7a1).

#### Reproducing the trial

From an installed client checkout, these steps prepare the trial and preview the first
performance slot. They do **not** contact a server or reserve a GPU:

```bash
python scripts/prepare_small_budget.py prepare --out trial \
  --workload workloads/azure-2024-05-12-smoke-30s.json.gz
# Save the printed plan and receipt pins separately. For a delivered trial, verify
# its trusted pins and skip preparation; never regenerate a new plan on the Pod.
python scripts/prepare_small_budget.py slot trial --slot pair-001-A \
  --receipt-sha256 "$RECEIPT_SHA"
```

The preview checks the files, the next slot, and previous slot receipts. The printed
recipe is **manual**, for an already-authorized, supervised Linux host. `begin` checks an
idle GPU/port and reserves that slot; `record` checks the owned listener, environment,
new SUT manifest and whether the GPU processes belong to that server before calling
`slogate ab record`. It does not manage Pod billing or guarantee a wall-clock cutoff.
Use the real GPU and process namespace; if the engine binary or GPU processes cannot be
identified, do not bypass the check. No cloud credentials belong in the performance
process environment. Keep model downloads and engine bootstrap outside measured slots.

Before collection, the estimate was 30.6 GPU-minutes for 12 E0-like replays or about
73 minutes with 12 E0-like cold starts, before other overhead. The observed single-GPU
window from host preflight through off-host archive verification was **59.89 minutes**,
not a billing reading or a guarantee that a repeat fits in 60 minutes. If an approved
window is insufficient, retain partial slots and report incomplete evidence rather
than changing the number of pairs. Preparation itself needs no Pod.

### Second trial: eager execution

**Decision, set before seeing B:** with the token budget back at **2048 on both arms**,
does forcing eager execution increase run-level TTFT p99 by **2,000 ms** or more?
A is the pinned E0 launch; B is exactly A plus `--enforce-eager`. In
[vLLM 0.30.0](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/vllm.py)
the flag disables **both torch.compile and CUDA Graphs**. A uses the default execution
policy; we do not assume every step replays a graph. A difference would measure the
effect of the flag, not isolate either mechanism. No worker trace is part of this gate.

| Fixed before measurement | Rule |
|---|---|
| System and load | Same single RTX 4090, software/model pins, 32 sequences, 8,192-token context. Replay all 787 arrivals over 30 s with `max_tokens=128`. |
| Sample | Six **new** adjacent A/B pairs in fixed order, two warmup requests per run, one pair per block. Never borrow an A from E0 or the 512 trial. |
| Performance | Unchanged 50 ms client checks and normal GC. Compare paired TTFT p99 (B minus A) against **+2,000 ms**, no absolute SLO. TPOT/ITL are secondary, not alternate ways to pass. |
| Correctness | Capture fresh native output IDs for A and B on separate correctness-only services. Same frozen four prompts, greedy, at most 24 output tokens. This checks the suite in batch-invariant mode, not all production outputs. |

**Measured, 2026-11-26 UTC.** All 12 slots passed the original 50 ms checks and
completed 787/787 requests each; none were excluded or rerun. The TTFT p99 was
higher with eager in **6/6 pairs**. The median paired increase was **+1,788.09 ms**,
with a two-sided sign interval of **[+1,737.37, +1,917.70] ms** (96.875% nominal
coverage under independent pairs). Its upper bound was **82.30 ms below** the
predeclared +2,000 ms margin: relative **pass**, not a speedup or an absolute SLO.
Fixed A-before-B ordering does not exclude time drift.

TPOT p99 went from **53.46 to 54.11 ms/token** and visible ITL p99 from **151.90
to 152.54 ms** (medians of the six run p99s per arm). Visible token counts differed
from final usage on 178 A streams and 186 B streams; these gaps are not kernel times.
The separate native-ID test passed all four cases with 24 matching output IDs per
case. The single-GPU window from preflight through off-host archive verification was
**43.90 minutes**, not a billing measurement. [All six pairs, in ms](results/eager-2026-11-26.csv).
Trial source: [`47da967`](https://github.com/dlinlabs/slogate/commit/47da96701d079dc1e97f1ea899ad2484a23ab689).
Both historical native collections can be [rescored from their original receipts](correctness.md#offline-native-recheck).

Local preparation and **read-only** preview (fresh output directory, no server):

```bash
"$CLIENT_PYTHON" scripts/prepare_eager.py prepare --out "$TRIAL" \
  --workload workloads/azure-2024-05-12-smoke-30s.json.gz
"$CLIENT_PYTHON" -m slogate vllm-exact prepare --ab "$TRIAL/ab" \
  --suite configs/correctness/qwen3-small-budget.json --out "$TRIAL/exact"
# Save the printed receipt, AB plan and exact spec digests independently.
"$CLIENT_PYTHON" scripts/prepare_eager.py slot "$TRIAL" --slot pair-001-A \
  --receipt-sha256 "$RECEIPT_SHA"
```

For a delivered, frozen trial, **verify its supplied pins and skip both `prepare`
commands**. The suite filename is historical; it contributes only the prompts and
decoding protocol, not the arm flags or previous outputs. Use only `prepare_eager.py`
for performance slots; it rejects the 512 receipt and vice versa.

Only after separate host and time-budget authorization, follow the
[native-ID capture steps](correctness.md#native-vllm-collection-for-the-small-budget-trial)
on the **new** exact spec. Save A's new reference plan digest off-host before B.
If correctness fails or is unverified, preserve the attempt and stop. Otherwise
use each performance `slot` preview's `begin`/probe/start/`record` steps in order.
For every slot record a fresh manifest and actual listener PID, then release only its
own server. Finish with `"$CLIENT_PYTHON" -m slogate ab report "$TRIAL/ab"`.
Read the [exit codes](#collect-a-comparison): an interval touching +2,000 ms is
inconclusive, bad measurements are invalid, and an empty plan is **not a pass**.
The previous trial's elapsed time does not guarantee this one fits in 60 GPU-minutes.
At the approved deadline keep partial evidence; never rerun a slot, extend the budget
or change the decision rule to finish. Export and verify before any Pod lifecycle action.

### Third trial: smaller CUDA Graph capture sizes

**Question:** Same workload, token budget and compilation mode: does restricting which
sizes vLLM prepares for CUDA Graph replay delay the first token? This differs from
`--enforce-eager`, which disables compilation **and** CUDA Graphs. Larger execution
shapes may have fewer opportunities to replay a graph, but we do not assume which steps
use one.

| What is set | A: reference | B: only change |
|---|---|---|
| Startup flags | Original E0 flags; omit `--compilation-config` | Add `--compilation-config '{"cudagraph_capture_sizes":[1,2,4,8]}'`. The quoted JSON is **one** argument. |
| Expected capture sizes at startup | `1,2,4,8,16,24,32,40,48,56,64` (pinned 4090 reference) | `1,2,4,8`, maximum 8 |
| Shared limits | 2,048 tokens per step, 32 sequences, 8,192-token context; no `--enforce-eager` | Identical to A. **8 is not a request limit.** |

**Decision fixed before B:** six fresh adjacent A/B pairs, one pair per block, two
warmup requests per run, then 787 arrivals in 30 s, with a 128-token output cap. Keep
normal GC, the 50 ms client checks and worker tracing off. Compare the **paired run-level
TTFT p99 increase (B minus A)** with **+2,000 ms**; no absolute SLO. For six valid pairs
with no request failures, an interval wholly below the margin passes, wholly above
fails, touching or crossing it is inconclusive. Report TPOT and ITL separately. Do not
borrow an A, retry a spent slot, or change the margin after seeing results.

**Measured, 2026-11-30 UTC.** All 12 untraced runs completed 787/787 requests
(9,444 total); none were excluded or replaced. The worst client check was **41.38 ms**,
below the unchanged 50 ms limit. B's TTFT p99 was higher than A's in every pair.
The median paired difference was **+808.27 ms**; the two-sided interval was
**[+617.72, +1,123.34] ms** (96.875% nominal coverage assuming independent pairs).
The upper bound was **876.66 ms below** the frozen +2,000 ms margin: relative **pass**.
There was no absolute SLO, and fixed A-before-B ordering cannot rule out time drift.

TPOT p99 went from **53.56 to 53.78 ms/token** and client-visible ITL p99 from
**153.38 to 153.06 ms** (medians of six run p99s per arm). ITL improved in only
three of six pairs. Visible token counts differed from final usage on **158 A**
and **169 B** streams; no samples were removed. Neither streaming metric decided
the verdict. On the separate correctness servers, the four fixed cases each
produced 24 identical native output IDs across arms; singleton and reverse-order
batched outputs also matched. A's reference plan was saved off-host before B.

Startup logs on both arms confirmed `VLLM_COMPILE` and `FULL_AND_PIECEWISE`.
After KV allocation, A completed the serving capture for 11 PIECEWISE and 7 FULL
descriptors; B for 4 and 4. These counts verify the startup change, not a replay
hit rate or a kernel-level cause. The timed correctness and performance phases
totaled **44 min 49 s**; initial preflight through verified off-host export took
**2 h 31 min 08 s** including setup and recovery. Neither is a billing reading.
[Six measured pairs (CSV, milliseconds)](results/small-graphs-2026-11-30.csv)
| [Trial source `d4a81f0`](https://github.com/dlinlabs/slogate/commit/d4a81f00d41121a1753fcd2b45c071c0d25343bc).

For a read-only breakdown of the **same** sealed TTFT p99 differences, see
[client timing before and after HTTP headers](ttft-phases.md). It is not a new verdict.

**Local preparation** (only when creating a new plan, with the pinned workload and
aiohttp 3.14.5; skip these two `prepare` commands for an already frozen delivery):

```bash
python scripts/prepare_small_graphs.py prepare --out "$TRIAL" --workload "$WORKLOAD"
python -m slogate vllm-exact prepare --ab "$TRIAL/ab" \
  --suite configs/correctness/qwen3-small-budget.json --out "$TRIAL/exact"
# Save the independently printed AB plan, receipt and exact-spec digests.
python scripts/prepare_small_graphs.py slot "$TRIAL" --slot pair-001-A \
  --receipt-sha256 "$RECEIPT_SHA"
```

`slot` prints the next recipe without reserving a slot or contacting a server. Only on
a separately authorized exclusive GPU: first collect **fresh** [native output IDs](correctness.md#offline-native-recheck)
on dedicated A and B servers. Compare four fixed prompts, singleton and reversed batch,
greedy with natural EOS or a 24-token cap. Stop on `fail` or `unverified`. Then run the
12 untraced performance slots, one server at a time; `begin` reserves the slot, `record`
checks the live server before replay. Finish with `slogate ab report "$TRIAL/ab"`.

**How we know the flag took effect:** both collectors bind the log to the listener's
stdout and inspect its startup prefix before sending the test requests and again after.
An argv echo is not enough. On vLLM 0.30.0 the engine must report eager off,
`VLLM_COMPILE`, `FULL_AND_PIECEWISE` and the assigned sizes/maximum. The final serving
capture **after KV allocation** must complete with the expected PIECEWISE count and a
completed FULL capture before warmup finishes. Keep the per-slot `server.log`, both
native `*.server.log` files, receipts and seals: offline reporting rechecks them.
A missing or unrecognized record is not a pass. The old default configuration was
seen in baseline logs; neither those logs nor a mock B log count as new GPU samples.
Startup proves configuration and capture, **not per-request replay or kernel latency**.
See the pinned [size resolver](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/vllm.py#L2151)
and [worker capture path](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/worker/gpu_model_runner.py#L6831).
