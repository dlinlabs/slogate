# Does tracing change the result we want to explain?

**Status: prepared and tested on CPU; no new GPU samples.** In six **untraced**
small-graphs pairs, B's run-level TTFT p99 was 808.27 ms later at the median.
[The header split](ttft-phases.md) located the change after the HTTP headers, not
in a particular kernel. This kit is a separate experiment, not another release gate.

### Frozen decision and stopping rules

| Phase | Question | New runs | Permission to continue |
|---|---|---:|---|
| `overhead-A` | With the default graph sizes on both sides, how much does the complete observer change TTFT p99? | 6 adjacent OFF/ON pairs | The entire **signed** ON-minus-OFF interval must lie strictly inside **(-200, +200) ms**. |
| `overhead-B` | Does the observer also stay within that bound with `[1,2,4,8]` on both sides? | 6 new OFF/ON pairs | Same rule, checked independently on B. Do not assume overhead transfers across graph modes. |
| `compare` | With the observer ON on both arms, which request intervals and matched worker shapes differ? | 6 **fresh** A/B pairs | Only after both controls qualify. Output is diagnostic, never a deployment pass. |

Odd pairs run OFF then ON (or A then B); even pairs reverse acquisition order.
The sign never reverses: overhead is ON minus OFF, comparison is B minus A.
The unit is the full run pair, not the token, request or worker step. Six independent
pairs give a two-sided sign interval with 96.875% nominal coverage. Counterbalancing
does not prove independence. A bound touching 200 ms in either direction, or an
interval crossing it, does not qualify. An interval wholly beyond the band in either
direction indicates material interference. The decision uses integer-nanosecond
request timings and unrounded linear-p99 numerators, not display values. Do not change the workload, pair count
or tolerance after a failed/inconclusive control.

The **200 ms** diagnostic band is about one quarter of the effect under investigation.
It is **not** the untraced +2,000 ms regression limit or the 50 ms client fidelity
check. Even two qualifying control intervals do not prove that the traces are
unbiased, identify a cause, or guarantee an overhead limit for every request. Never
subtract an estimated overhead from the historical gate or pool any diagnostic slot
with it. Reserve new dates, directories and permissions. At roughly 149 s per replay
as in the saved trial, even **replays alone** would take about 30 single-GPU minutes
per phase, 90 minutes for all three. Setup, 36 starts in the full design, warmup,
teardown, validation and export are extra. There is no cost guarantee.

### Local preparation, no host access

In an installed client checkout with the [original workload](../workloads/README.md):

```bash
python scripts/trace_kit.py prepare --out "$KIT" --workload "$WORKLOAD"
# Save plan_file_sha256 independently as PLAN; it hashes this kit's plan.json bytes.
python scripts/trace_kit.py preview "$KIT" --plan-sha256 "$PLAN" --slot overhead-A-01-A-off
python scripts/trace_kit.py report "$KIT" --plan-sha256 "$PLAN"
```

`prepare` refuses an existing output directory. `preview` only prints argv and named
environment values as **data**; it does not reserve anything, spawn vLLM or contact a
server. An empty kit reports `incomplete` (exit 4), zero sealed slots and no comparison.
For a delivered bundle, verify its separate SHA-256, internal manifest, source commit
and supplied plan pin; **skip `prepare`**. There is no `ab/plan.json` in this kit.

### CPU-only client preflight (v2)

Before spending GPU time, run this with the installed client on the intended
Linux **CPython 3.12.3** build, from the checkout root and in the same client
environment that will be used for `begin` and `record`:

```bash
"$CLIENT_PYTHON" scripts/trace_kit.py client-preflight "$KIT" --plan-sha256 "$PLAN"
```

Exit 0 means the **client** passed. The JSON on stdout includes the observed
`gc_frozen` count, three independent clean samples and a client-runtime digest.
It does not check GPU readiness, reserve a slot, qualify observer overhead or
authorize a run. Save the JSON privately, outside `kit/slots/`.

The v1 check assumed `gc.get_freeze_count()` must be zero. In a retained
preflight and five fresh local Linux 3.12.3 interpreters, the count was **375**
with GC enabled and thresholds `(700, 10, 10)`, even without loading `site`
or slogate. CPython counts objects in its [permanent generation](https://github.com/python/cpython/blob/v3.12.3/Modules/gcmodule.c#L1961-L1969);
its normal collector can [move immortal objects there](https://github.com/python/cpython/blob/v3.12.3/Modules/gcmodule.c#L425-L432).
Neither 0 nor 375 is a universal expected value.

V2 compares the measured client with **three new processes** launched via the
same executable, `-I -S -B`, an empty environment and `/` as their working
directory. They read the GC state before importing inspection libraries. Their
counts must agree **exactly** with each other and the client. The executable,
mapped Python runtime and build metadata must match. Unavailable, unstable,
different-build or mismatched samples block the trial; there is no fallback to
the current heap. GC must still be enabled, thresholds unchanged, debug flags
off and no active trace/profile function. The probes run outside the timed replay.
This is a point-in-time comparison, not proof of the entire history of the heap:
never call `gc.freeze()`, `unfreeze()`, `collect()` or disable GC to qualify.

`begin` repeats the check **before** reserving a slot. The digest bound at the
first reservation must match subsequent reservations, and the same slot's pre-
and post-replay observations are checked and saved. Off-host validation reads
those receipts; it does not sample the analysis machine. The 50 ms fidelity
checks and the **(-200, +200) ms** overhead decision have not changed.

**No in-place upgrade:** the v2 plan has a new schema, trial ID and file pin.
Read v1 reports with their [original source](https://github.com/dlinlabs/slogate/commit/b06cf9aded435b0ebfd4f82bb6058ba5f83c8db9).
An invalid first OFF, a separate startup-only diagnostic, and a later
pre-reservation stop (0 slots, `incomplete`) remain three different outcomes.
None is an OFF/ON pair. The new trial needs a new directory and a new approved
window referring to **its own plan pin**, even on the same host.

### What OFF and ON have in common

Use the **same Linux host, physical RTX 4090, driver, client and engine venv paths,
installed code, toolchain, model revision, mount paths and working directory** for all
three phases. Both arms use the E0 Qwen3 configuration: 2,048 tokens per step, 32
sequences, context 8,192; no `--enforce-eager`, no prefix cache, one GPU. Only B
adds `--compilation-config '{"cudagraph_capture_sizes":[1,2,4,8]}'`. Each slot starts
a new engine and a fresh client. Keep normal CPython 3.12.3 GC, no profiler, the 50 ms
client checks, the 787 scheduled arrivals in 30 s, and 128 output tokens per request.

Build a wheel from this release. Install **that same wheel in both environments**:
use the [client constraints](../configs/client/e0-py312-linux.txt) on the client;
on the pinned vLLM 0.30.0 / Torch 2.13.0+cu130 / CUDA 13.0 engine install the
wheel with `--no-deps`. Keep statistics enabled. Leave `VLLM_PLUGINS` unset so the
installed general plugin can be discovered. Do not switch venvs when switching trace
mode. A new Pod needs separate permission/time to provision these environments and
the [pinned model](../configs/sut/vllm-0.30.0_qwen3-4b-instruct-2507_rtx4090.json);
verify an offline snapshot and its weight hashes before collecting. The operator
delivery includes a model SHA-256 list and cold-host instructions; it does not
include model weights or engine wheels. Do not run
`scripts/gpu/run_aa.sh` or reuse a previous kit's cold-start helper, grant or TTL.

On a cold host, provision only inside an explicitly approved setup window. From
the verified checkout, with `CLIENT_PYTHON` and `ENGINE_PYTHON` pointing to two
fresh 3.12.3 venvs and `WHEEL_DIR` an empty private directory:

```bash
"$CLIENT_PYTHON" -m pip wheel --no-deps --wheel-dir "$WHEEL_DIR" .
"$CLIENT_PYTHON" -m pip install -c configs/client/e0-py312-linux.txt "$WHEEL_DIR"/slogate-*.whl
"$ENGINE_PYTHON" -m pip install --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cu130 \
  'vllm==0.30.0' 'torch==2.13.0+cu130'
"$ENGINE_PYTHON" -m pip install --no-deps "$WHEEL_DIR"/slogate-*.whl
"$CLIENT_PYTHON" -m pip check
"$ENGINE_PYTHON" -m pip check
```

For the first download choose a **new owner-only HF_HOME**, allow networking only
for provisioning, and download the complete pinned revision (no file filters).
Verify all files using the delivery's independent model hashes, then switch to
offline mode. If `nvcc` or CUDA 13 build headers are missing, use the isolated
compiler setup in the handoff; do not silently replace the engine runtime.

In every slot: run two untagged warmups, scrape `/metrics`, perform and drain the
measured replay, scrape again, then send **one untagged postflight** outside both
windows. This lets a subsequent worker call poll events left pending by the last
measured step without synchronizing in the measured path.
Warmup, measured streams and postflight must finish cleanly through the final
usage-only event and `[DONE]`; HTTP 200 alone does not count. In both modes the
scrapes must bracket the measured monotonic window, with **2** prior and **787**
additional completed requests in the native counters.

| Setting | OFF | ON |
|---|---|---|
| Server environment | Both `SLOGATE_TRACE_DIR` and `SLOGATE_TRACE_SLOT` absent | The absolute `worker/` path and this slot's 64-hex tag, exactly as previewed |
| API middleware / client | No trace middleware or request tags | `--middleware slogate.trace_requests.TraceMiddleware`; measured requests only get opaque IDs |
| Evidence | End-user TTFT, fidelity and boundary metric scrapes | Same, plus joined request boundaries and worker steps with observed graph mode and deferred CUDA events |

### On an explicitly authorized host only

Use a private `0700` directory, `umask 077`, one exclusive idle GPU and port 8000.
Retain the provider-supplied Pod ID for window checking; never store the API key in
argv, traces or the window. Only `VLLM_API_KEY` from the private environment goes
to the local HTTP client/server. Use a clean process environment; don't pass cloud
credentials. Set absolute `CLIENT_PYTHON`, `ENGINE_PYTHON`, `HF_HOME` and consistent
CUDA paths; `HF_HUB_OFFLINE=1`, `PYTHONNOUSERSITE=1`, `VLLM_BATCH_INVARIANT=0`.

Each phase needs **fresh operator approval** for the same host and a separately retained
SHA-256 of a private UTF-8 window JSON. Required keys are `schema` (`trace-kit-window-v1`),
`pod`, `phase` (`overhead-A`, `overhead-B` or `compare`), `plan_sha256`, `approved_utc`,
`ssh_until_utc`, `budget_until_utc`. Timestamps use `YYYY-MM-DDTHH:MM:SSZ`.
Do not silently renew a phase window. The kit stops its own live operations three
minutes before the earlier deadline. `serve` is the foreground **parent of one owned
server** and reserves 10 additional seconds for child cleanup. It does not stop a Pod,
kill unrelated workers or manage billing. Keep enough time for setup and off-host
export; an interrupted or timed-out server is not an orderly measured sample.

For each assigned slot, from the **same checkout root**:

1. `python scripts/trace_kit.py begin "$KIT" --slot "$SLOT" --plan-sha256 "$PLAN" --window "$WINDOW" --window-sha256 "$WINDOW_SHA"`
   checks the idle host and prerequisite controls, and exclusively reserves the slot.
   `D` is the returned `slot_directory`; `CFG` is `config_file`. Apply only the specified
   ON/OFF switches. Save any operator stderr/control receipts **outside** `slots/`.
2. Before loading the engine, generate `"$D/engine.json"` with
   `"$ENGINE_PYTHON" scripts/gpu/probe_engine.py "$CFG"` and `"$D/sut-info.json"` with
   `"$CLIENT_PYTHON" scripts/gpu/collect_host.py "$CFG" "$D/engine.json"` under the selected
   mode. Use `serve` in a dedicated foreground terminal under the same approved
   slot/window. It starts only the pinned engine with the assigned argv (no `eval`),
   creates `server.log` and `launch.json`, and waits for an explicit stop or deadline:
   `"$CLIENT_PYTHON" scripts/trace_kit.py serve "$KIT" --slot "$SLOT" --plan-sha256 "$PLAN" --window "$WINDOW" --window-sha256 "$WINDOW_SHA"`.
   Wait for readiness and the planned **serving** graph capture after KV allocation.
3. In a second terminal with the same environment, use the actual API PID from `launch.json`:
   `"$CLIENT_PYTHON" scripts/trace_kit.py record "$KIT" --slot "$SLOT" --plan-sha256 "$PLAN" --window "$WINDOW" --window-sha256 "$WINDOW_SHA" --server-pid "$PID"`.
   Keep the server running until this returns; the writer's process, open file and
   byte prefix are bound live. Then request stop (this command writes a receipt;
   only the supervising parent signals its child):
   `"$CLIENT_PYTHON" scripts/trace_kit.py stop "$KIT" --slot "$SLOT" --plan-sha256 "$PLAN" --window "$WINDOW" --window-sha256 "$WINDOW_SHA"`.
   Wait for the foreground supervisor's **exit 0**, an orderly shutdown receipt and
   all its workers to exit. If capture failed, preserve it and stop only the owned
   job, without manufacturing a success receipt.
4. `python scripts/trace_kit.py seal "$KIT" --slot "$SLOT" --plan-sha256 "$PLAN" --window "$WINDOW" --window-sha256 "$WINDOW_SHA"`
   rechecks the idle GPU/port, startup evidence, all-file hashes, population, joins
   and trace coverage after shutdown. Retain the printed seal digest off-host. Preview
   the next assigned slot only after sealing. Never replace a failed/partial slot,
   skip ahead, or reuse overhead-ON measurements as comparison runs.

For offline export, preserve the **entire** kit including `worker/`, manifests and
all failures. Verify a separate archive digest on the destination and actually
extract it. `report` rechecks sealed raw evidence; the saved summary is not the source
of truth. Report exits: `0` complete diagnostic, `3` invalid evidence, `4` incomplete,
unqualified overhead or insufficient comparable shapes; `1` bad input/operation.
No diagnostic exit code is a release decision. Raw logs, request pseudonyms, window
files and process/hardware records are **private**.

### How to interpret a qualified traced comparison

- **Queue vs execution vs delivery:** join the actual SSE ID to the API's observed
  external/internal ID pair and an independent core enqueue witness. Use same-domain
  Linux `CLOCK_MONOTONIC` with client calibration before/after. The segments run from
  client launch to enqueue, first scheduling, first token-bearing core output **batch**,
  API observation, ASGI send entry and first client content. Aggregate at each run's
  *total* TTFT p99 ranks before subtracting A from B. A missing, conflicting or
  duplicate join is not zero. No GPU completion, socket flush or equivalence of the
  first native token with the first visible text is observed.
- **Dispatch vs shape:** require a bound single worker, a clean last-step footer, no
  window-crossing steps, known dispatch/padding and ready CUDA duration on all recorded
  measured steps. Check legal graph padding, a terminal outcome for each pending
  event, and at least 100,736 measured request-visits (787 x 128; non-speculative,
  at most one output token per visit). That lower bound is necessary, not proof
  of full worker coverage. Compare **within the same scheduled token and request counts**;
  inspect the mode mix and host/current-stream CUDA time, especially above 8 tokens.
  Unmatched shapes are listed separately. Shared counts do not guarantee identical
  context lengths or token allocations. Step time is not exclusive kernel time or a
  per-request share of TTFT. A complete log of a hook cannot prove coverage outside it.
- **Independent aggregate check:** take differences of queue and prefill histogram
  counters, not differences of unrelated p99s. Both histograms and finished-request
  counts must account for the original 787 requests. Counter resets, changed series
  or missing coverage block interpretation. These aggregate means are **not** the
  request-matched tail components; compare their direction rather than adding them.

Pinned implementation references, checked 2026-12-02:
[API request-ID selection](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/serve/engine/serving.py),
[internal ID assignment](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/engine/input_processor.py#L262-L279),
[scheduler events](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/sched/scheduler.py),
[first API output processing](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/engine/output_processor.py#L655-L691)
and [native histograms](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/metrics/loggers.py#L852-L879).
