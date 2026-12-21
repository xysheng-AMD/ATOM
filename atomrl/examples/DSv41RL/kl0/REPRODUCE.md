# Reproducing the numbers of the KL=0 report

Every number in [`../report/lora-kl0.zh.md`](../report/lora-kl0.zh.md) comes from runs of `run_kl0.sh` (KL=0) or
`run_kl0.sh` with `STANDARD=1` (the standard configuration on the same code), audited by the scripts in `repro/`
below. The full training logs and traces are large and stay out of the repository; `repro/data/` holds the small summary
records those scripts wrote for the reported runs (run names anonymized) and, under `data/collapse/`, the callback and
eval lines extracted from the collapse-study logs, so every table can be recomputed without a
GPU:

```bash
cd atomrl/examples/DSv41RL/kl0/repro
python3 -I perf/perf_rounds.py            # section 3 table, 4-step parity verdicts
python3 -I long/verl_compare.py           # section 4
python3 -I long/cmp25.py data/run25 --k k25-1,k25-2,k25-3 --s s25-1,s25-2,s25-3
python3 -I long/run25_groups.py           # section 5, 25-step runs
python3 -I long/cmp100.py data/run100 --k k100-1,k100-2 --s s100-1,s100-2
python3 -I long/run100_table.py           # section 5, 100-step table
python3 -I collapse/summn2.py             # section 6, collapse study
python3 -I collapse/cmpc.py selftest data/collapse
```

## Scripts

| Script | Role |
|---|---|
| `repro/parity/audit.sh <run> [<standard run>] [steps]` | wrapper: `tally.py` then `split_check.py` |
| `repro/parity/tally.py`, `review.py`, `summary64.py` | per step: reads `trace/` and compares the rollout, old-policy and training FP32 log-probs of every response token as int32 bit patterns, pairwise, no tolerance; checks the callbacks line, weight sync, packing and the 128 x 8 batch; with a standard run of the same prompts, steps 2-4 timing against it (`paired.json`) |
| `repro/parity/split_check.py` | counts prompts split across two prefill batches and the rows they affect |
| `repro/parity/parity_check.py` | the official gate the 4-step performance runs passed (re-checks the records against the original standard run; needs the original record directories `packref1` / `packzero<N>`, not committed) |
| `repro/long/j25.py`, `j100.py` | per-run judge of a 25- / 100-step run after `tally.py --steps N`: timing (verl convention: step time minus evaluation time), tokens, validation, reward, entropy, and for KL=0 runs the zero-KL gate at every step plus the evidence records (`EVID=1`) |
| `repro/long/cmp25.py`, `cmp100.py` | cross-run comparisons, pre-registered before the runs (gates and report-only lines as in their headers) |
| `repro/long/verl_compare.py`, `run25_groups.py`, `run100_table.py`, `repro/perf/perf_rounds.py` | the report's tables from the records above |
| `repro/collapse/cmpc.py`, `summn2.py` | judge and 100-step summary of the standard-configuration collapse study |
| `repro/evid/sitecustomize.py` | evidence hook loaded with `EVID=1` (module origins, bindings, switches, per-step parameter checksums) |

`tally.py`, `review.py`, `summary64.py`, `split_check.py`, `parity_check.py`, `j25.py`, `j100.py`, `cmp25.py`,
`cmp100.py` and `cmpc.py` are the scripts the reported runs were judged with, pinned before the runs. Their logic is
unchanged; only paths, run names, the self-tests' synthetic run names and comments / docstrings (references to
internal notes removed) changed, and one report-only label in `cmp25.py`. The four summary scripts are new and read
only the records in `repro/data/`.

## Runs

| Name in `repro/data` | Command | Records |
|---|---|---|
| `perf/rounds.json`: `standard`, `first`, `round1`, `round2-partial`, `round2`, `round3`(+`-rerun`), `round4`(+`-rerun`) | 4 steps: `STANDARD=1 bash run_kl0.sh` for `standard`; the KL=0 runs at each round's code (the final code is `round4`) | `tally.py` checked / validated records |
| `run25/k25-1..4`, `run25/s25-1..5` | `LONG=1 STEPS=25 VAL_EVERY=25 CKPT=0 EVID=1 bash run_kl0.sh` (k), the same with `STANDARD=1` (s) | `j25.json` |
| `run100/k100-1..2`, `run100/s100-1..2` | `LONG=1 STEPS=100 EVID=1 bash run_kl0.sh` (k), the same with `STANDARD=1` (s) | `j100.json` |
| `collapse/T1`, `T2`, `F1`, `F2` (+ `-cont`, `-cont2`, `-cal`) | standard 100-step run plus `EXTRA_OVERRIDE` `algorithm.rollout_is=token` (T) or `force_on_policy_ratio=true` (F), steps 71-100 resumed from the step-70 checkpoint | callbacks / eval lines |

For a new run: `bash repro/parity/audit.sh <run> [<standard run>] [steps]`, then for 25 / 100 steps
`python3 -B repro/long/j25.py <run> k25` (or `j100.py <run> k100`), and put the `j25.json` / `j100.json` files
under `<dir>/<name>/` for `cmp25.py` / `cmp100.py`. Expect the timings to move with the node and the sampled
responses; the bitwise verdicts must not.

## Report number -> source

Expected values are what the scripts print on `repro/data`.

**Conclusions (结论)** summarize sections 2-5; each number is below.

**Section 1 (configuration)**: LoRA rank / alpha 32 on layers 20-39, 128 prompts x 8, temperature 1, response limit
2048, learning rate 3e-5, one update a step, old policy recomputed each step, packing on:
`configs/dapo_dsv41_flash_lora_routed_1node_kl0.yaml` with the overrides `run_kl0.sh` adds (the standard
configuration: `../configs/dapo_dsv41_flash_lora_routed_1node.yaml`). Training EP8, rollout 2 x TP4+EP4: the same
config.

**Section 2 (what was fixed)**

| Number | Script / source | Expected |
|---|---|---|
| ~14% of response tokens with train-rollout log-prob difference > 0.1 in the standard configuration | `run100_table.py` (AtomRL's `mismatch/frac_abs_gt_0.1`, standard runs, steps 1-4) | 14.5% / 14.6% |
| 4 steps, 4096 responses, ~6.5 M positions, three pairs bitwise identical | `perf_rounds.py` (`round4` row; `audit.sh` on a new run) | rows 4096, positions 6,493,952, mismatches [0, 0, 0] |
| prompt split across prefill batches: 4-12 responses a step | `split_check.py` on a run with chunked prefill on (`affected_rows`) | diagnostic, records not committed |
| 1-byte GEMM differences by row count; 125 residual elements at layer-1 Engram; ~8100-row, 80 MiB prefill over the 64 MiB all-reduce limit; >10,000 unequal shared-expert components after one step | diagnostic measurements made while locating each difference (tensor dumps); the fix for each is in the code (see README) | not reproduced by a script here |

**Section 3 (performance)**

| Number | Script | Expected |
|---|---|---|
| standard 217 s; first 1047 s, 20.7%; round 1 287 s, 75.3%; round 2 255 s, 85.1% (79.8% midway); round 3 247 s, 87.3%; round 4 242 s, 89.7% (rerun 89.6%) | `perf_rounds.py` (median of steps 2-4; tokens/s/card over the standard run's) | 216.657 / 1047.490 20.71% / 286.859 75.31% / 254.729 85.10% (`round2-partial` 79.82%) / 247.169 87.34% / 241.540 89.72% (240.009 89.60%) |
| 1047 -> 242 s, 4.3x | `perf_rounds.py` last line | 4.34x |
| 33.6 GiB a card for the frozen-expert cache | `KL_FROZEN_RELEASE ... cached_bytes` line that `runtime/expert_cache.py` prints at every step end in `train.log` | 33.62 GiB |
| 42-47% of recompute / update time reloading frozen experts (first version); normalizer 30.3 -> 0.46 ms, expert backward 28.4 -> 17.5 ms; round-3 ~23 s less generation; round-4 6-7 s less update; ~25 s (13 + 12) gap to the standard config; isolating the GEMM +0.3% GPU time | profiler / micro-benchmark and same-input replay measurements of the tuning rounds | not reproduced by a script here |

**Section 4 (verl #8403)**

| Number | Script | Expected |
|---|---|---|
| verl 315.6 s/step, 601.3 response tokens/s/card, 49.2% -> 68.9% | public: [verl#8403](https://github.com/verl-project/verl/pull/8403) description (whole-step mean 315.60 s; 37,951,531 response tokens over 25 steps; 504 and 705 of 1024 correct at steps 0 and 25); `verl_compare.py` constants | 601.3; 49.22% -> 68.85% (+19.63) |
| ours 229.8 s (3 runs, 228.4-230.9), 1.37x | `verl_compare.py`, `cmp25.py` (`PERFMEAN`) | 229.8, 228.4-230.9, x1.37 |
| 831.3 vs 601.3 response tokens/s/card, 1.38x | `verl_compare.py` | 831.3, x1.38 |
| first 25 steps of the 100-step run: 1.36x (1 run) | `verl_compare.py` | 232.61 s, x1.36 |
| previous report's 1.53x (standard configuration vs verl) | [`../README.md`](../README.md) LoRA comparison (25-step mean 206.4 s) | 1.53 |
| scoring fallback changed 0 of 180k responses | offline rescoring of the saved traces with both scorers (not committed) | — |

**Section 5 (correctness)**

| Number | Script | Expected |
|---|---|---|
| KL 0 at every step: 25 steps x 4 runs, 100 steps x 2 runs | `run25_groups.py` ("bitwise / KL 0 at every step: True"), `run100_table.py` / `cmp100.py` (`verdict OK`, `KL0=OK`) | True / OK |
| 100-step validation table | `run100_table.py` (and `cmp100.py` `VAL` lines for the means) | the table as printed |
| KL=0 steps 50-100: 79%-81%, mean 79.9%; standard 74.3%; +5.6 points | `run100_table.py` | 79.0-81.3%, 79.9%, 74.3%, +5.6 |
| standard peaks at step 40 (~77%); entropy 0.45 -> 0.03; k3 ~0.008 -> ~3; KL=0 entropy 0.35-0.40 late | `run100_table.py` (entropy / native k3 windows), `cmp100.py` | 0.461 -> 0.029 / 0.028; 0.0088 / 0.0079 -> 2.98 / 3.26; KL=0 0.378 / 0.363 |
| 25 steps (4 vs 5 runs): reward -0.8 points; step-25 validation 65.9% vs 68.4% | `run25_groups.py` | -0.84; 65.9% vs 68.4% |
| 100-step pair, first 25 steps: reward -0.3 points; validation at steps 20 / 30 ~1.7 points lower | `run100_table.py`, `cmp100.py` | -0.33; -1.7 / -1.7 |
| improvement over 25 steps: KL=0 +15.5 (4 runs), standard +17.7 (5 runs); verl +19.6 | `run25_groups.py`, `verl_compare.py` | +15.5, +17.7, +19.63 |

**Section 6 (issues and limits)**

| Number | Script | Expected |
|---|---|---|
| ratio pinned to 1 (F): collapse delayed ~15-20 steps, the other run 4-6 steps more (inferred); token-level IS (T): no collapse, entropy rises instead; one run 0.002 above the collapse line | `collapse/summn2.py`. F logs no entropy; its series is the proxy `cmpc.PA + cmpc.PB * mismatch/frac_abs_gt_0.1` (fit on the standard run). Delay: F1's two-step calibration resume measured entropy 0.267 at steps 71-74 (`RUN F1cal ENT`), a level the standard runs' entropy reaches at steps 55-58 (`data/collapse/s100-*.log`), so ~15-20 steps; F2 vs F1 from the proxy windows and `D30` (95 vs 89). Collapse line 0.26 (`cmpc.P_COL`): F2+y proxy at steps 91-100 0.2622. T: `ENT` windows of T1+x / T2+x | F1cal ENT 0.2669; s100 `D30` 50 / 53; F1+x / F2+y `D30` 89 / 95; F2+y PROX 91-100 0.2622; T 91-100 entropy 1.7855 / 1.1363 |
| hipBLASLt: wrong results under concurrency, 8%-87% in the single-card minimal reproducer; +0.3% GPU time for isolating it | minimal reproducer and its report to hipBLASLt (not in this repository); the isolation and its self-check are `runtime/slot_vjp.py` and `selfcheck/` | — |
| periodic spot checks passed once on each of two nodes | spot-check replay of a recorded input (not committed) | — |
| 33.6 GiB a card | as in section 3 | 33.62 GiB |
