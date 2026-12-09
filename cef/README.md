# Alternating TSP research in 0921

Use \`runCEFTSPDataTrial.py\` for the shared first round and
\`runCEFTSPDataBatch.py\` to advance either the dynamic or fixed-data branch.
The algorithm agent submits one complete solver, its measured incumbent ID
and hash, one hypothesis, and evidence references through
\`submit_solver_candidate\`. The host records the source diff and requires
four valid paired training cases on the exact submitted source by default.
The formal score always uses all 128 training instances.

The default \`--selection-mode scale_balanced\` gives each nonempty size bucket
equal weight and applies a 0.015-percentage-point guard on the fixed 64 cases.
\`equal_instance\` and \`legacy_tolerance\` are available for comparison.
The solver process gets IPC grace beyond the nominal case time. Formal
validity uses measured solver time with 0.25 seconds of tolerance.
Algorithm and data agents default to 96 provider attempts per round each,
with a reminder in the last three turns. Frozen launch settings are inherited
by both branches. TSPLIB60 takes a single frozen solver from each branch.

Complete historical benchmarks can be read with
\`cef.round_benchmark.load_snapshot_result\`; journals can be opened with
\`cef.store.Archive(..., read_only=True)\`.

## Earlier entry points and archive terminology

The following sections document the previous protocols retained for their
own entry points and historical archives.

Current `runCEFAuto.py` (2026-11-15): dynamic data/algorithm research, retained historical candidates, then one terminal shared sample from adopted historical challenges. See [parameters, manual/automatic commands, output and resume semantics](../docs/TERMINAL_SELECTION.md). Final export and TSPLIB use the terminal-selected source; round monitoring retains its separate research-only meaning.

Current alternating TSP reference backend: **SCIP Windows 64-bit**, without WSL.
See [Windows backend and acceptance](../docs/cef_tool_loop/WINDOWS_REFERENCE_BACKEND.md).

Authority: `../docs/cef_spec_v1_3/sources.json`. Historical engines, candidates and experiments are preserved. CEF explicitly implements the new Planner/Editor action loop rather than the old PlanStep/ARCH_SPEC workflow.

## Current common-start experiment (2026-10-28)

The user-approved extension is described in
`../docs/superpowers/plans/2026-10-28-cef-common-start-experiments.md`.
`runCEF.py` currently uses DeepSeek Flash, seed `[2025]`, 10 complete-PAB
iterations and 8 evaluation workers. It enables `common_start_probe=True`,
`probe_states=8`, `probe_seconds=3.0`. Edit these values directly in that file.

Every generated candidate still receives a full 64-instance training evaluation.
During a measured non-improvement/stagnation, the Planner can request
`compare_from_states` when the action context lists a usable measured pair.
This performs short executions of two complete programs from identical saved
training solutions, with two frozen restart seeds. These diagnostic executions
are separate from formal measurements and cannot promote a candidate. A supported
probe may guide one explicitly requested integration revision, which consumes
one normal iteration and is evaluated on all 64 instances again. The final
TSPLIB29 test calls the frozen solver normally, without a saved starting route.

New runs are saved under `experiments/pab_common_start/`. Inspect
`search/integration_summary.json` and `search/probes/` for the diagnostic-to-code
evidence, plus the existing `search/best_solver.py`, `test/results.jsonl`,
`test/summary.json` and `billing_summary.json`. CPU/model usage includes diagnostics;
money is accounting only. An unavailable probe is not automatically fabricated.
Set `common_start_probe=False` for the retained plain PAB workflow.

Before a revision or common-start experiment is submitted, the same Planner
checks the proposed action against measured values, bound source versions and
the evidence for its interpretation. Corrections are applied as exact, atomic
edits; corrected notes and their cited evidence enter the next Editor input.
`Planner check` lines show this internal work. These calls use the same DeepSeek
model and are metered separately; they do not count as additional PAB iterations.
The repair/acceptance record is `../docs/cef_agent_repair_acceptance_20261030.md`.

The pre-change full snapshot is
`C:/Users/REVIEW_USER/Desktop/eohagent/backups/0921_before_common_start_20261028_221242/0921`.
Its sibling
`backup_manifest.json` records all 64,691 verified files and SHA-256 digests.
Historical data and result files remain in place.

The following section describes the retained plain-PAB mode and older settings;
the current defaults above and `runCEF.py` are authoritative for manual launches.

## Entry and configuration

**Current manual experiment:** `0921/runCEF.py` independently calls DeepSeek to
generate a new complete A+B algorithm for each configured seed. It starts each
repeat from the original NN+2-opt source, with fresh model history and archive;
the historical winning ILS/PAB source is never supplied. Only the complete PAB
candidate is evaluated. P, PA and PB are not executed or ranked.

Settings are `model`, `base_url`, `seeds`, `iterations`, `workers` and `output_dir`.
Defaults are seeds `[2025, 2026, 2027]`, one generation iteration per repeat,
four independent evaluation processes and 60 seconds per instance. The default
one iteration matches the earlier good result, which came from one edit package.
Each repeat evaluates the newly generated PAB on 64 training instances, freezes
the best valid generated program, then independently tests it on TSPLIB29.
That is 64 training plus 29 test tasks per successful one-iteration repeat.
The original source is an explicitly unmeasured bootstrap parent, not a fallback
result. Increase `iterations` to use joint scores/errors as feedback in subsequent
generations within a repeat; every iteration still measures only one PAB.

```powershell
python .\runCEF.py --check
python .\runCEF.py
```

Results are under `experiments/pab_generation_repeats/`, one `tsp_s<seed>_<time>`
folder per repeat. Read `search/best_solver.py`, `test/summary.json`,
`billing_summary.json` and `repeat_summary.json`; the series JSON links every
attempt and its status. Failed repeats remain visible and prevent reporting an
all-repeat mean. They are not retried or replaced with historical code. Subsequent
configured seeds still run as distinct attempts. SDK calls, actual usage and
official account-balance observations retain the existing accounting workflow.
Money and usage do not stop iteration-mode search.

DeepSeek does not support the requested sampling seed, so the seed controls solver
randomness and is not claimed to reproduce model outputs. Each repeat makes new
independent provider requests. `--check` validates configuration/data/preflight
compatibility without model calls, solver executions or experiment directories.

This is labeled `evaluation_policy=joint_only`, a PAB-only experimental variant.
There are no individual-edit or interaction measurements and no such quantities
are invented. One iteration tests fresh-generation quality, not the causal benefit
of feedback. The original four-variant CEF mechanism is retained separately.
The earlier fixed-solver replication helper `scripts/cef_fixed_pab.py` and exact
historical copy `algorithms/tsp_pab.py` remain available but are not invoked here.

## Retained CEF search runtime

The remaining documentation describes shared CEF infrastructure and the original
full-contrast policy. Current runCEF.py uses its explicitly labeled joint-only
branch; the full-contrast default remains available through explicit search JSON
configurations in `0921/scripts/run_cef.py`.
There is one model: Planner/Editor describe deciding what to change and writing
that change, using the same configured model. The former `MODEL_REVISION` was
service-version metadata, not a second model; the launcher no longer asks users
to configure it or claims to know the exact serving revision on each launch.
The retained search helper reads
the existing `0921/.env` and starts each seed from the shared initial solver in a
fresh directory, then optionally runs all TSPLIB29 cases after search is frozen.
It does not load the previous generated ILS as its starting solver. DeepSeek model
sampling is independent; the configured seeds control solver execution only.

The provider uses the official OpenAI Python SDK (verified with 1.109.1 and 2.54.0,
`httpx==0.28.1`, Python 3.11+). The internal launcher retains standard DeepSeek settings
`BASE_URL`, `MODEL`, `STREAM`, `REASONING_EFFORT` and `EXTRA_BODY`; its default is
`base_url="https://api.deepseek.com"`, `stream=True`,
`reasoning_effort="high"`, `extra_body={"thinking": {"type": "enabled"}}`.
The network layer uses `AsyncOpenAI` behind the existing synchronous CEF entry so
an asyncio deadline can cancel the entire request, even while streaming heartbeats.
Both Chat Completions and Responses use SDK parsing. SDK retries are disabled.
The current launcher uses 65536 output tokens (including reasoning), a 600-second
per-dispatch deadline and one explicit transport redispatch. Each dispatch has
its own durable request, response, usage and attempt index. The redispatch uses
identical parameters but can generate a different answer and incur another charge;
partial output is never stitched together. JSON, truncated-output, missing-usage
and algorithm-validity failures are not transport-retried. Legacy configurations
without `transport_retry_limit` retain zero retries.
Planner decisions are checked before entering an action. Missing or incorrectly
typed fields (including the required integer `edit_count` for `revise`) trigger
one explicit, journaled format-correction request to the same model; no controller
inference supplies the missing design choice. Raw replies, validation failures and
repair call IDs are retained, and completed repair calls replay without recharging.
Small live checks use `diagnostic_run=true`;
their training subset and short solver deadline are labeled in state, export and
test records. Formal CEF search configurations continue to use all 64 training instances and
the formal 60-second solver limit.

Action validation also checks current candidate/event/card identities before any
experience mutation or tool execution. `profile` accepts every known program,
including a program whose evaluation failed; profiling produces diagnostic facts
and does not promote its eligibility or fitness. Revision parents remain restricted
to eligible programs. Unknown targets/references and invalid experience updates
are returned in the explicitly journaled correction request instead of being
silently replaced by a different target. B1 keeps its historical eligibility
validation private and does not receive it through the visible action context.
Evaluation/inspection feedback includes raw error summaries and solver source
locations; Planner/Editor receive the actual runtime import/builtin/dunder rules.
No sandbox restriction was relaxed. The progress line reports valid offspring so
an all-invalid iteration is visible rather than appearing to be an improvement.
`direct` sets the HTTP client's `trust_env=False`; `environment_proxy` enables it.
The existing `.env` variable `apikey` remains supported via `API_KEY_ENV`.
SDK/stream identities and installed SDK versions are frozen in new configurations;
the old urllib connectivity receipt cannot validate this changed transport. The
first new launch therefore runs one complete-code preflight and preserves its
outcome/cost. Historical run manifests, source snapshots and results stay unchanged;
use a fresh run configuration for this revision. The explicitly recorded 2026-10-28
streaming complete-code preflight is cached for a matching SDK/environment identity.

```powershell
$py = 'C:\Users\REVIEW_USER\.cache\0921-fssp-runtime\Scripts\python.exe'
& $py C:\Users\REVIEW_USER\Desktop\eohagent\0921\runCEF.py --check
& $py C:\Users\REVIEW_USER\Desktop\eohagent\0921\runCEF.py
```

`--check` makes no API request, runs no solver and creates no experiment folder.
Results go under the configured `output_dir`, one directory per launch
and seed. `search/best_solver.py` is the selected program; `test/summary.json` and
`launch_summary.json` contain the test and combined summaries. Search has a fixed
60-second per-instance cap. Normal search completion occurs only after `iterations`
edit proposals have been evaluated and archived; inspect/analyze/profile actions do
not consume an iteration. Proposals count regardless of whether they improve the
algorithm. Money, tokens, calls, case counts, total runtime and aggregate analysis
time are accounting only. Individual request/worker deadlines and tool correctness
rules remain operational protections. Fatal errors interrupt with `failed`; they
are not silently retried or labeled successful completion. An early Planner finish
violates iteration-mode protocol. Legacy bounded JSON runs retain their old policy.

Billing uses raw provider usage and official account-balance snapshots, not a
manually frozen peak-price estimate. `billing_summary.json` separates known token
totals from requests with unknown usage; a reservation is never actual consumption.
`balance_before.json` and `balance_after.json` retain the official JSON including
currency and decimal balance strings; `provider_usage.json` retains returned usage.
The account balance decrease is an account-wide observation, not an authoritative
per-request invoice: other clients, recharge, grant expiry and delayed settlement
can affect it. The generation API does not provide a debit amount, so
`provider_reported_cost` stays null. Use provider console bills for exact attribution.
Failure to query balance is recorded as unavailable and never stops search.
A matching passed complete-code preflight is reused. Otherwise a new separately
recorded complete-code check uses the same explicitly frozen transport-retry
policy. Its identity includes output allowance, per-request timeout and retry limit.
The 2026-10-28 64k receipt is in
`acceptance/cef_sdk_64k_recovery_20261028/preflight/receipt.json`.
Final testing uses no model calls.

Each new directory under `output_dir` contains:

```text
tsp_s2025_<timestamp>/
  search/best_solver.py   # Selected complete solver
  search/facts.jsonl      # Search decisions, model responses and training results
  test/summary.json       # TSPLIB29 aggregate result
  test/results.jsonl      # Per-instance test results
  launch_summary.json    # Combined search and test summary
  billing_summary.json   # Real usage and observed account balance change
  provider_usage.json    # Unmodified API usage objects
  balance_before.json    # Official account balance before this launch
  balance_after.json     # Official account balance after this launch
```

An edit package is an internal group of proposed code changes, not an installed
software package. One-edit packages compare the original and modified program;
two-edit packages measure the original, each edit alone and both edits combined.
Users do not need to configure this to start an experiment. The runtime prints
the full output path at launch; different seeds/launches receive new directories.

The initial solver is evaluated on 64 training instances once before planning.
A single-edit iteration evaluates P and PA (128 case tasks); a two-edit iteration
evaluates P, PA, PB and PAB (256 case tasks). These are solver executions, not
model requests. P is measured again in each package, preserving the package-local
paired comparison. The results determine selection and become feedback for the
next Planner/Editor decision. Invalid single edits never skip the joint candidate.
Only completed edit iterations count toward `iterations`; diagnostic tool actions
can add executions. The selected solver is frozen before the independent TSPLIB29
test, whose results never feed back into search.

`workers=4` runs at most four fresh solver processes concurrently. Training cases,
profile cases and final-test cases share this bounded scheduling mechanism. Each
process retains one numerical-library thread, its own solver seed, memory cap and
deadline. Controller threads coordinate these isolated processes; they do not
execute solver code. Planner, Editor, complete-package aggregation and subsequent
iterations remain ordered because they depend on previous outputs. Progress such
as `Evaluate step_0 | 8/256 | workers=4` counts completed evaluations (including
invalid results); archive records retain the actual candidate and instance IDs.

Parallelism changes wall-clock resource contention and can change a time-limited
solver's result. Concurrency is therefore frozen as `evaluation_workers` and in
the environment manifest, and must be matched across compared methods. The sum
of per-case times is not the elapsed duration of a parallel batch. An idealized
256-by-60-second batch takes 256 minutes serially or 64 minutes with four workers;
startup, CPU contention, early returns and failures affect observed time.

The complete-code preflight still uses one model request at a time. Reuse compares
the same model/route/sampling/SDK/environment identity while excluding only the
solver concurrency field; increasing local solver concurrency does not require
another paid model connectivity test. Historical receipts remain unchanged.
Final testing through `scripts/run_cef.py test` imports the search's frozen runtime
snapshot when available. An experiment already running before this revision keeps
its original serial search and test; new settings apply to new launches.

From the project root in PowerShell:

```powershell
$py = 'C:\Users\REVIEW_USER\.cache\0921-fssp-runtime\Scripts\python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $py 0921/scripts/run_cef.py --help
& $py 0921/scripts/run_cef.py validate --config 0921/configs/cef_v1_3/fssp.current.json
& $py -m unittest discover -s 0921/tests -p 'test_cef_*.py'
```

The existing 0921 entry also dispatches CEF, when the working directory is 0921:

```powershell
Set-Location C:\Users\REVIEW_USER\Desktop\eohagent\0921
& $py -m agent_ahd.experiments.run_task_search cef --help
Set-Location C:\Users\REVIEW_USER\Desktop\eohagent
```

Use the direct `scripts/run_cef.py` entry from other directories: the repository root contains a separate old `agent_ahd` package that otherwise shadows the 0921 compatibility package.

`configs/cef_v1_3/{tsp,fssp}.template.json` contain actual audited data and environment identities. Unknown model, credential and tariff fields are deliberately null and cause validation errors. `fssp.acceptance.json` is a bounded implementation acceptance manifest using the existing authorized DeepSeek route. Its frozen off-peak tariff has an expiry; do not reuse an expired tariff or overwrite its completed run. Create a new explicit configuration and new result directory for later work.

The completed live run freezes its own runtime revision. `fssp.current.json` binds the working source after two independently reviewed boundary fixes (CRLF and B3 constants); use it for current configuration validation. Do not modify the completed run's manifest or substitute current files into its snapshot. Resume requires the original bound revision; a source mismatch correctly fails validation.

```powershell
& $py 0921/scripts/run_cef.py preflight --config <new-config.json> --env-file 0921/.env
& $py 0921/scripts/run_cef.py run --config <new-config.json> --env-file 0921/.env
& $py 0921/scripts/run_cef.py resume --config <same-config.json> --env-file 0921/.env
& $py 0921/scripts/run_cef.py status --run-dir <run-directory>
```

Preflight requests a complete code response, composes the exact edit and checks
the entry. It does not use its generated program as a search candidate. Transient
transport failures may be redispatched only under the recorded policy; every
attempt and unknown usage is retained. A matching passed receipt is required.

Deadline comparison allows only 1 microsecond for floating-point clock subtraction
noise, preserving the actual measured duration. Millisecond-scale overtime still
fails; the configured 60-second case limit is unchanged. Generated algorithms are
instructed to reserve return-time headroom within their granted budget.

Run ownership is acquired before journal recovery. Live owner locks are never stolen. A provably dead owner receipt is preserved under `owner.abandoned.*.lock` before exclusive reacquisition. Unknown owner status fails closed.

## Runtime and data

`engine.py` is task-independent. `tasks.py` supplies only input, seed code, feasibility, objective and grouping. TSP is a complete nearest-neighbor/2-opt seed; FSSP is complete NEH. All subsequent internal solver code is editable, including an entire algorithm replacement as one edit. No native GLS function slot or 1000-iteration cap is imposed on CEF.

Each package reserves 128/256 case runs before Editor invocation. P/PA/PB/PAB are composed from the same immutable parent, evaluated in per-instance rotated order with fresh processes, then archived regardless of improvement. Invalid singletons do not prune a safe joint. Raw scores remain package-local observations; selection uses the specified aggregate over valid complete measurements. Legal history remains selectable and global ranking is independently maintained. Missing values never become fabricated numeric scores.

`facts.jsonl` is the fsync'd append-only authority. It contains decisions, provider requests/responses and usage, package failures, complete candidate bindings, execution starts/results, measurements, contrasts, tools, cards/revisions and termination. Each new launch and its case debit share one durable record. Unknown interrupted outcomes are marked and not silently rerun. A torn final append is preserved before repair; interior corruption fails. Unknown interrupted model usage retains its conservative token hold. A completed response is replayed by logical call ID without another provider request.

`sources/` stores immutable content-addressed candidate code; `runtime_snapshot/` freezes the implementation files named in the manifest. Resume verifies the current configuration/source bindings and continues untouched work, rather than clearing failure history. `result.json` and `best_solver.py` bind the selected archive-ranked source. Budget termination needs no extra model summary call.

Analysis, profiling and inspect are optional explicit actions. Analysis sees only the mode-appropriate training event view, has a total process deadline and memory cap, and is charged separately. Profiling has deterministic per-case IDs and uses the same managed case quota. The Planner receives recent events and ranked cards; explicitly selected older cards and their source events also reach the independent Editor. Interpretation revisions never replace numerical facts.

Windows workers use sanitized environments, restricted imports/builtins, an audit denial of file/network/process access, memory-limited Job Objects and external deadlines. This is defense in depth, **not a claim of a reliable hostile-code OS sandbox**. Arbitrary dependency imports are unavailable; the fixed allowed modules are documented in the Editor interface. Candidate code never receives test data, reference values, credentials or storage handles.

## Data provenance

### TSPLIB reporting policy (user updated 2026-11-09)

Fresh runs use original TSPLIB EUC_2D matrices (`floor(distance + 0.5)` per edge) verified against raw coordinates. Solver and scorer receive the same original matrix. Original reference values remain fixed, including rd100=7910. Report
`100 * (original-distance closed-tour length / frozen original reference - 1)`
in percent, retain negative values, and average individual gaps arithmetically.

New records use `evaluation_metric=tsplib_original_distance_v1`, `original_distance_gap_pct` and `mean_original_distance_gap_pct`. Generic `gap_pct`/`mean_gap_pct` remain percentages. Historical unrounded records retain their original metric and fields; they are not rescored or relabelled.

The original64 and newly generated unit-square training instances retain their original continuous matrices without a second rounding step. New launchers bind original TSPLIB matrices automatically. Start a new experiment rather than modifying a frozen run. Unlabelled or mixed metrics are rejected.

- `data/cef_v1_3_20261026/tsp_manifest.json`: historical import; all 64 original TSPAEL64 matrices, coordinates and realizing optimal tours were checked. Fresh configurations bind its original integer TSPLIB29 matrices under the new explicit metric.
- `data/cef_fssp_U01_v1_3_20261026/manifest.json`: 64 50-job U01 instances. The local author generator uses integer processing times; the main specification requires U01. Original/corrected generator copies and hashes explicitly disclose this minimal distribution correction while retaining Python `randint(2,20)` machine selection and draw order. This is not byte-identical reproduction of the old integer sample files. Final Taillard references are read from the original author text upper-bound headers, not the newer Zenodo CSV.
- Data-generation seed, model sampling policy and per-instance solver seeds are distinct manifest entries. Fresh workers reset Python and NumPy to the same explicit solver seed. This new specification supersedes the historical NumPy-stream policy; old scores are not silently mixed.

The early `fssp_data_blocker.json` is retained as investigation history; its distribution conflict was explicitly resolved by the corrected manifest above. File names alone are never accepted as alignment evidence.

## Comparison modes and external evaluation

Set `mode` to CEF, B0, B1, B2, B3 or B4 in a new configuration. B0 uses single whole changes and parent/child observations; B1 is the disclosed no-performance-history subset-selection adaptation; B2 exposes raw results without automatic contrast/card feedback; B3 adds selected-parent/child change memory; B4 exposes the current structured table with no historical cards. B2/B3 analysis receives raw scores and may compute its own differences. These modes share adapters, seeds and resource limits; they do not replay an identical trajectory or claim to reproduce original external papers.

Final testing is a separate, explicit command after a source is frozen:

```powershell
& $py 0921/scripts/run_cef.py test --run-dir <frozen-run> --test-config <test-config.json> --output <new-test-output>
& $py 0921/scripts/run_cef.py import-external --manifest <baseline-manifest.json> --results <raw-results.json> --output <new-import.json>
```

Test configuration contains `instances` (exact frozen test manifest), `test_repeats` (same as search manifest) and `evaluation_seeds` keyed `instance_id:repeat`. Full TSPLIB29/Taillard110 is mandatory. Each case has a 60-second external limit; results include raw objective, gap percent, validity and time. Failures make the aggregate unavailable instead of being dropped. Test output is never fed back to search cards. External manifests must state model/source/budget/environment/data/reference identities and algorithm boundary/internal limits; native EoH GLS limits belong in that baseline manifest, not in CEF solver generation.

Implementation acceptance is separate from algorithm performance. Unit fixtures and B-level real component execution are explicitly labeled; neither establishes a live model loop or competitive final benchmark performance.
