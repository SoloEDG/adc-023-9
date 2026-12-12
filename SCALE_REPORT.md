# Per-task value-scale adaptation — acceptance report

- Scenario: seed `29`, 3 tasks, 256 episodes/task, reward units [1.0, 100.0, 0.01], 8326 valid transitions, 16 mixed batches.
- Numeric gates: value preservation ≤ `1e-10`, one-step gradient ≤ `1e-08`.
- Overall: **ALL GATES PASS**

## Gate results

| Gate | Result | Key measurement |
|---|---|---|
| `e2e_reference_gradient` | PASS | canonical 16 batches; max pooled gradient diff vs independent reference = 7.105e-15 (tol 1e-08) |
| `e2e_reference_parameters` | PASS | max shared-theta diff after all steps = 4.441e-16 (momentum 7.105e-15); plan mismatches=0 |
| `stats_cumulative_population_per_task` | PASS | per-task cumulative population moments match independent full-history recompute; version=16; receipts=16; counts total=8326 vs records=8326 |
| `stats_no_history_defaults` | PASS | fresh registry snapshot: mean=0, std=1, count=0, version=0 for every task |
| `value_preservation_across_scale_change` | PASS | 8326 known states; max true-unit prediction change after scale-only advance = 0.000e+00 (tol 1e-10); model fingerprint/theta unchanged=True; scale moved=True; new-plan raw denorm drift diagnostic=4.052e+02 (fresh plan affects only the next learning batch) |
| `one_step_gradient_vs_independent_reference` | PASS | plan version 3 on mixed batch 3 (541 transitions): our-vs-independent analytic max gradient error=2.776e-17 (tol 1e-08); FD(1e-5)-vs-ref=7.746e-11, FD-vs-ours=7.746e-11; real submit theta error vs reference update=0.000e+00, momentum=0.000e+00 |
| `failed_and_duplicate_batch_fingerprints` | PASS | failed attempts=['empty:raised', 'future:future behavior version', 'blank-id:raised']; failed-batch fingerprint/state unchanged=True; local duplicate no-advance=True; canonical duplicate=True; canonical failure unchanged=True |
| `shared_model_not_isolated` | PASS | shared trainable parameters=7 (one Policy/one momentum/one optimizer for all 3 tasks); tasks in mixed batch=[0, 1, 2]; task-related state is scale anchors only; per-task policies present=False; finite=True |
| `performance_time_budget` | PASS | median stream=0.000878957s <= naive=0.000897332s |
| `performance_peak_state_budget` | PASS | tracemalloc peak stream=304175B <= naive=1067108B |

## Statistical state per task

| task | unit | transitions counted | cumulative mean | cumulative std (floored 1e-4) | independent mean | independent std |
|---|---|---|---|---|---|---|
| 0 | 1.0 | 2752 | 404.120317763 | 681.573783859 | 404.120317763 | 681.573783859 |
| 1 | 100.0 | 2762 | 39551.4015538 | 67085.417033 | 39551.4015538 | 67085.417033 |
| 2 | 0.01 | 2812 | 26.4068538294 | 45.0734611759 | 26.4068538294 | 45.0734611759 |

## True-unit value preservation

- Known states evaluated: 8326
- Maximum absolute prediction change: `0.000e+00` (threshold `1e-10`)
- Scale advanced version 2 → 3; scale actually moved: True
- Model fingerprint unchanged: `b34ab035c6938cd19711…`

## One-step gradient vs independent explicit plan

- Max analytic gradient error: `2.776e-17` (threshold `1e-08`)
- Finite-difference cross-check errors: vs reference `7.746e-11`, vs production `7.746e-11`
- Real submit theta error vs reference update: `0.000e+00`

## Failed / duplicate batch fingerprints

- Combined (model+scale registry) fingerprint after first commit: `3badd4736180eed0ad65ea3bb82e33e2b1eda9ed444ccbb0f50d7cfb068b9105`
- Combined fingerprint after three failed submissions: `3badd4736180eed0ad65ea3bb82e33e2b1eda9ed444ccbb0f50d7cfb068b9105` (identical: True)
- Combined fingerprint after duplicate submission: `3badd4736180eed0ad65ea3bb82e33e2b1eda9ed444ccbb0f50d7cfb068b9105` (identical: True)
- Model-only fingerprint after first commit: `d8bfe5b4acd1190fee86f64aa441c0988cf2dd51cc78b19237505ee42194d69f`
- Registry version 1 → 1 (must stay equal); per-task counts {0: 148, 1: 147, 2: 185} → {0: 148, 1: 147, 2: 185}

## Performance budget vs full-history recompute reference

- Median step time over 9 paired repetitions (all samples in JSON): streaming **0.8790 ms** vs naive-history **0.8973 ms** → time budget PASS (paired median delta +9.3 µs).
- tracemalloc peak over a full sequence: streaming **304175 B** vs naive **1067108 B** → memory budget PASS.
- Public `ScaleTrainer.submit` median: 0.8961 ms.

Persistent statistics footprint with all committed records counted:

| committed batches | committed transitions | stream accumulators bytes | stream registry total bytes | naive history+archive bytes | naive archive bytes |
|---|---|---|---|---|---|
| 1 | 480 | 872 | 2017 | 20940 | 16052 |
| 4 | 2083 | 872 | 5512 | 115464 | 95828 |
| 8 | 4176 | 872 | 10260 | 296512 | 260940 |
| 16 | 8326 | 872 | 19856 | 878320 | 805916 |

The streaming core is three `(count, sum, sum_sq)` accumulators per task (constant in trajectory count); its registry total grows only with the number of idempotent batch receipts. The naive reference retains every target plus a full snapshot archive per statistics change.

Growth sweep (median step seconds; persistent bytes at final commit):

| episodes/task | transitions | stream ms | naive ms | stream bytes | naive bytes |
|---|---|---|---|---|---|
| 64 | 2083 | 0.8794 | 0.8798 | 5512 | 115464 |
| 256 | 8326 | 0.8838 | 0.9036 | 19856 | 878320 |
| 512 | 16379 | 0.8581 | 0.9367 | 38332 | 2870376 |
| 1024 | 32513 | 0.8934 | 1.1414 | 75048 | 10117752 |

## Task-scale dominance diagnostic (value-head gradient energy share)

| task (unit) | legacy unscaled share | std-normalised share |
|---|---|---|
| 0 (1.0) | 0.0956 | 0.2943 |
| 1 (100.0) | 0.8335 | 0.3559 |
| 2 (0.01) | 0.0708 | 0.3498 |

All timing samples and full fingerprints are in `reports/scale_verification_report.json` and `reports/scale_bench.json`.
