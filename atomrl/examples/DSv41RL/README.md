# DeepSeek-V4.1-Flash RL on MI355X

LoRA and full-parameter RL on DeepSeek-V4.1-Flash with AtomRL (native Megatron training,
colocated ATOM rollout) on AMD Instinct MI355X, each run with the algorithm and per-step work of
a published NVIDIA-platform result. [中文](README_cn.md)

- **LoRA, against verl #8403 on 8 GB200** (same work, including LoRA on the routed experts):
  203.0 s a step on 8 MI355X against 315.6 s, **1.55x**. Over 25 steps, the statistic verl
  reports, it is 206.4 s and 1.53x (1.46x on the 25-step median). Validation accuracy rises from
  50.5% to 67.6% in 25 steps; verl's goes from 49.2% to 68.9%.
- **Full-parameter, against Miles' recipe on 16 GB300**: 140.6 s a step on 16 MI355X against
  672 s, **about 4.8x**. Validation accuracy rises from 0.49 to 0.80 in 80 steps.
- Model, algorithm, data, samples per step, length limits, sampling and optimizer match the
  reference in both cases. Full-parameter RL of this model on 16 GPUs is bound by moving several
  terabytes per step and by software overhead, not by GPU math, so that row compares systems and
  recipes rather than GPUs (see "Why full-parameter RL is faster here").

## Examples

| Example | Config | Method | Training | Rollout | Hosts |
|---|---|---|---|---|---|
| `dsv41-flash-lora-routed-1node` (L1) | `configs/dapo_dsv41_flash_lora_routed_1node.yaml` | LoRA rank 32 on layers 20-39: attention, shared expert, routed experts | Megatron EP8, full recompute, packed rows | ATOM, 2 TP4 replicas with expert parallelism, colocated | 1x8 |
| `dsv41-flash-lora-routed-zeroadv-1node` (L2) | `configs/dapo_dsv41_flash_lora_routed_zeroadv_1node.yaml` | L1, training only rows with a gradient | as L1 | as L1 | 1x8 |
| `dsv41-flash-fullparam-2node` (F1) | `configs/grpo_dsv41_flash_fullparam_2node.yaml` | all parameters; router and expert bias frozen | Megatron PP2 x EP8, full recompute, streamed expert optimizer | ATOM, one TP8 x EP8 engine a node, BF16 experts and dense, R3 | 2x8 |
| `dsv41-flash-fullparam-zeroadv-2node` (F2) | F1 + `algorithm.skip_zero_advantage=true` | F1, training only rows with a gradient | as F1 | as F1 | 2x8 |

DeepSeek-V4.1-Flash release: 40 layers, 384 routed experts with 6 active plus a shared expert,
FP8 dense weights and FP4 routed experts.

## Workload and parity

| | LoRA (verl #8403) | Full-parameter (Miles) |
|---|---|---|
| Reference | verl #8403's 25-step DAPO run, 8 GB200 (2 nodes x 4) | Miles' DeepSeek-V4.1-Flash recipe, 16 GB300 (4 nodes x 4) |
| Data, samples per step | DAPO-Math-17k, 128 prompts x 8 = 1,024 | DAPO-Math-17k, 16 prompts x 8 = 128 |
| Lengths, sampling | responses up to 2,048 tokens with thinking, temperature 1.0 | responses up to 2,048 tokens with thinking, temperature 0.8 |
| Loss | DAPO: clip 0.2 / 0.28, token mean, advantages not divided by std, no KL or entropy term; old-policy log-probs recomputed every step | GRPO: clip 0.2 / 0.28, token mean within a sequence then sequence mean, no KL; routing replay (R3) |
| Optimizer | Adam lr 3e-5, betas 0.9 / 0.95, one update a step | Adam lr 1e-6, betas 0.9 / 0.98, weight decay 0.1, one update a step |
| Trained | LoRA rank 32 / alpha 32 on layers 20-39: attention, shared expert and routed experts; on the routed experts the model-width factor is shared by all experts and the expert-side factor is per expert, as in verl | all parameters, router and expert bias frozen, as in Miles |
| Precision | rollout on the released FP8 dense and FP4 experts on both sides; training in BF16 | BF16 training and BF16 rollout on both sides |

What the comparisons rest on:

- verl #8403 ran on GB200, not GB300; no step time for full-size DeepSeek-V4.1 LoRA on GB300
  has been published.
- verl's training forward calls vLLM's own operators, so its rollout and training log-probs are
  bit-identical; here they are not (see "Train-inference mismatch").
- Miles' 672 s was measured before Miles made two optimizations its default (skipping the
  redundant old-policy forward, and leaving zero-advantage samples out of training), so, like
  F1, it computes the old-policy pass and trains every sample.
- F1 trains with TP1 / PP2 / EP8, Miles with TP4 / PP2 / EP8. F1 keeps the experts' fp32
  master weights and the parked trainer weights in host memory, which takes about 2.3 TB of the
  nodes' 2.9 TB; Miles runs under a container limit of about 626 GB a node and keeps both on
  NVMe. F1 also uses five training-side optimizations and records decode CUDA graphs only.

## Results

Every run behind these tables is in `measured/` (`comparison_runs.csv`, `lora_runs.csv`,
`lora_steps.csv`); the charts come from `report/data/` through `report/plot_charts.py`.

### LoRA: 8 MI355X against verl #8403 (8 GB200)

| | L1, MI355X | verl #8403, GB200 | Ratio |
|---|---|---|---|
| Step, median of steps 2-24 | **203.0 s** (201.9-204.5) | 315.6 s (25-step mean) | **1.55** |
| Step, 25-step mean | 206.4 s (205.7-207.9) | 315.6 s | 1.53 |
| Step, 25-step median | 203.0 s | 297.3 s | 1.46 |
| Generation / old-policy / update / adapter sync | 62.7 / 39.8 / 90.5 / 9.4 s | 102.8 / 40.7 / 143.7 / 27.5 s | 1.64 / 1.02 / 1.59 / 2.9 |
| Mean response length over 25 steps | 1,475-1,485 tokens | 1,482 tokens | same |
| Adapter sent each step | 3.53 GB | same structure | |

- Each figure is the median of three 25-step runs, with their range in brackets. The 25-step
  figures include step 1, a one-time cost of about 340 s, and leave out the validation
  evaluation inside step 25, as verl's table does. verl's mean is lifted by a few long steps (up
  to 470.7 s), so both the mean and the median are listed.
- On the previous code, LoRA on the routed experts cost about 13 s a step: +4.6 s generation,
  +0.9 s old-policy, +4.5 s update, +3.3 s sync. Without it the step was 198.8 s, but that is
  less work than verl does, so it is not compared.

**L2: training only rows with a gradient**

| | L2, MI355X | verl #8403, GB200 | Ratio |
|---|---|---|---|
| Step, median of steps 2-24 | 118.6 s (118.0-120.0) | 315.6 s | 2.66 |
| Step, 25-step mean | 124.4 s (121.2-124.6) | 315.6 s | 2.54 |
| Generation / old-policy / update / sync | 63.0 / 13.5 / 32.6 / 10.0 s | 102.8 / 40.7 / 143.7 / 27.5 s | |

- When all 8 responses to a prompt score the same, their advantages are zero and they carry no
  gradient; here that is about 73% of the rows each step, since a truncated response scores as
  wrong. L2 leaves them out of the update and the old-policy pass and still normalizes the loss
  over the whole batch.
- Skipping zero-advantage rows leaves the loss and the gradient unchanged: on the
  full-parameter run the gradients match to bf16 reduction order. The LoRA configs pack
  sequences dynamically, so dropping rows changes how the rest are packed; that moves the
  numbers as much as changing `max_tokens_per_gpu` does and is not specific to skipping.
- verl #8403 computes both passes on those rows, and Miles now skips them by default. L2
  measures that framework optimization; L1 is the like-for-like comparison.

![Step time](report/charts/fig1_step_time.png)

### Full-parameter: 16 MI355X against Miles (16 GB300)

| | F1, MI355X | Miles, GB300 | Ratio |
|---|---|---|---|
| Step | **140.6 s** | 672 s (11.2 min) | **about 4.8** |
| Log-prob + training | 74.4 s | 472 s | about 6.3 |
| Generation + weight sync | 66.2 s | 200 s | about 3.0 |
| Step with the optimizer state all on NVMe, as Miles, and no CUDA graphs (an earlier configuration) | 420.0 s | 672 s | 1.6 |

- 140.6 s is the median of steps 2-79 of an 80-step run, leaving out step 40, which holds the
  validation evaluation (77 steps; mean 142.5 s). Phase medians: 32.4 s generation, 5.4 s
  log-prob, 69.0 s update, 33.7 s weight sync. The four phases add up to the step within 0.02 s,
  and the wall clock of steps 43-79 matches the step times plus evaluation (5,140 s against
  5,131 s). Step 1 is a one-time cost and not counted.
- Of the 66.2 s for generation plus weight sync, about 29 s is inference. The other 37 s hands
  the GPUs between training and inference: 28.6 s of zero-copy weight transfer (2.46 TB into the
  two engines in 145 rounds, with the engines allocating weight memory as it arrives), 2 s to
  park the trainer's parameters in host memory, 3 s to wake the KV cache and recapture CUDA
  graphs, and about 3 s, counted under generation, to put the engine to sleep and bring the
  trainer's parameters back.
- Miles' figures are from its documentation: 11.2 min a step on the recommended TP4 / PP2 / EP8
  layout, 200 s of it the rollout wait with weight sync included and the other 472 s training
  and log-prob. Another line of the same page says "2 min weight sync + rollout, ~8 min train +
  log-prob", which does not add up to 11.2 min; 200 s plus 472 s does (672 s), as does the other
  layout (493 + 449 = 942 s, 15.7 min), so 200 s is used. The step ratio uses only the 672 s and
  does not depend on the split.
- Training accounts for most of the gap: 472 s against 74.4 s, while generation plus sync is
  200 s against 66.2 s. Even if Miles generated and synced as fast as F1, its step would still
  take about 3.8 times as long.
- F2 (only rows with a gradient) takes 125.8 s, about 5.3x, the same median of steps 2-79 of an
  80-step run without step 40. Phase medians: 32.1 s generation, 3.2 s log-prob, 58.4 s update,
  31.1 s weight sync.

### Why full-parameter RL is faster here

The step is spent moving data and in software overhead; the part that GPU math and HBM
bandwidth set is small, and the three GPUs' peaks for it are close.

- **GPU math is a small part (estimate).** About 13.5B parameters are active per token, about
  30 GFLOP per token forward. A step has about 215,000 tokens and five forward passes' worth of
  work (log-prob, update forward, recompute, backward), about 33 PFLOP, or 2 PFLOP per GPU:
  under a second at the BF16 dense peaks below. Miles' own layouts point the same way: one
  recomputes an extra forward, yet both train in 450-470 s.
- **Several terabytes move every step.** Each GPU holds about 34B parameters; their optimizer
  state (fp32 master plus BF16 moments) is about 272 GB a GPU and fits in neither GPU nor host
  memory, so both systems stream it to NVMe every step.
- **What each of Miles' system choices costs on MI355X**, changing one thing at a time:

| Changed as in Miles | Cost on MI355X |
|---|---|
| Experts' fp32 master on NVMe instead of host memory | +48 s a step in the update, all disk I/O |
| Trainer weights parked on NVMe instead of pinned host memory during generation | about +25 s a step (614 GB a node written and read back in 27.8-29.1 s, against 2-3 s to host memory) |
| Generation without CUDA graphs (Miles keeps decode CUDA graphs; shown only for scale) | +120 s a step in generation |

  The first two are what the host memory buys, about 73 s together. Adding them to F1 gives an
  estimated 214 s, still about 3.1x faster than 672 s; the rest is the training and inference
  engines themselves, which Miles does not break down. The three measurements were taken on an
  earlier configuration at 204 s a step.
- **Inference has the same hardware bound on both sides; the rollout gap is outside it.** Each
  decode step reads the selected BF16 experts from HBM, and both GPUs have about 8 TB/s, which
  puts 2,048 decode steps at about 20 s at best (estimate). F1 generates in about 29 s, about
  14 ms a decode step. Miles does not say how its 200 s splits between inference and handoff,
  but its handoff does more every step: the engines release all of their weight, KV-cache and
  CUDA-graph memory when they sleep and take it back when they wake, the trainer's weights go
  to NVMe and come back (about +25 s a step when done the same way on MI355X, table above), and
  the engram tables are kept in host memory. In its documentation, turning on decode CUDA
  graphs alone took the rollout wait from 493 s to 200 s, so that phase is bound by software
  overhead.

![Full-parameter single factors](report/charts/fig4_full_single_factor.png)

### Training effect

**LoRA against verl's published validation curve** (128 problems x 8 samples, 2,048-token
responses, temperature 1.0, one seed)

| Step | 0 | 5 | 10 | 15 | 20 | 25 |
|---|---|---|---|---|---|---|
| verl #8403, 8 GB200 | 49.22 | 52.44 | 53.81 | 58.69 | 64.36 | 68.85 |
| L1, median of three runs | 50.49 | | | | | 67.58 |
| L2, median of three runs | 50.59 | | | | | 67.87 |
| L1 without routed-expert LoRA, evaluated every 5 steps, previous code | 49.71 | 50.39 | 53.61 | 57.32 | 61.52 | 67.77 |

- verl evaluates on its own fixed 128 problems; these runs use 128 DAPO-Math-17k problems held
  out of training. At step 25 the three L1 runs score 67.29-69.04% and the three L2 runs
  66.70-68.36%. The same base model already scores 49.7-52.5% at step 0 across runs, so a single
  evaluation moves by 1-2 points.
- All runs train on the same prompts in the same order. Mean training accuracy over 25 steps is
  0.527 / 0.519 / 0.517 for the three L1 runs and 0.520 / 0.521 / 0.519 for L2, a difference of
  0.001 ± 0.003 (standard error across runs).

![LoRA validation accuracy](report/charts/fig2_lora_validation.png)

**Full-parameter against Miles' published results**

| | F1, MI355X | Miles, GB300 |
|---|---|---|
| Validation accuracy, 256 problems x 4, same problems throughout | 0.492 -> 0.694 -> 0.804 (steps 0 / 40 / 80) | not published |
| Training reward, 5-step mean | 0.512 -> 0.704 (last 10 steps) | 0.51 -> 0.78 over 80 steps |
| Mean per-token train-inference \|Δ\| | 0.017-0.027 nats | 0.017-0.025 nats |
| Train-inference KL (k1, Miles' `train_rollout_kl`) | 0.0012-0.0020 | 0.0012-0.0017 |

- The training reward starts at the same level and rises the same way, and ends about 0.08
  lower. Miles publishes only the first and last values, from its TP4 / PP1 / EP16 layout, with
  its own prompt order and seed, so one run cannot tell where the difference comes from.
- Two runs of the same configuration can differ by 0.03-0.05 in mean training accuracy over 40
  steps, though they train on the same prompts (per-step accuracies correlate at 0.93-0.98), so
  training effect is compared across several runs. Skipping zero-advantage rows against not
  skipping, four 40-step runs each (three of the eight on the previous code): training accuracy
  differs by -0.005 ± 0.013 and step-40 validation accuracy by -0.018 ± 0.022 (standard error
  across runs), both within the run-to-run spread. F2's validation accuracy over 80 steps is
  0.494 -> 0.709 -> 0.782.

![Full-parameter convergence](report/charts/fig3_full_convergence.png)

### LoRA optimizations, one at a time

Each row turns one optimization off in the configuration without routed-expert LoRA (198.8 s a
step); 7 steps, mean of steps 2-6:

| Turned off | Step | Generation | Old-policy | Update |
|---|---|---|---|---|
| none (three runs) | 198.8 s | 58.7 | 44.3 | 89.1 |
| CUDA graphs in ATOM | 353.7 s (+155) | 218.8 | 44.2 | 88.6 |
| sequence packing (one sequence a micro-batch) | 264.1 s (+65) | 58.5 | 68.6 | 130.3 |
| 4 hardware queues a GPU (back to 8) | 267.8 s (+69) | 60.9 | 63.1 | 137.1 |

- The k1, `ppo_kl` and PPO clip fraction of these runs match the baseline: the switches change
  speed only.
- The sparse-attention Triton kernel cannot be turned off alone here: the reference
  implementation does not fit in memory, and the 10,240-token packing and the single level of
  recompute rely on the memory it frees. Measured on its own, on one node, it took 103 s off
  the step.
- The hardware queues matter when training and ATOM share a GPU on ROCm: at 8 a GPU they open
  27-28 hardware queues, more than the scheduler maps at once, and the training kernels lose
  about 30% of their time.

### Train-inference mismatch

On response tokens, with r = rollout log-prob - training old-policy log-prob: k1 = mean(r),
k3 = mean(e^r - r - 1), |Δ| = mean|r|. k1 lets positive and negative terms cancel; k3 and |Δ| do
not.

| | L1, MI355X | verl #8403 |
|---|---|---|
| k3 | 6.7e-3 | 0 |
| mean \|Δ\| | 0.0445 | 0 |
| tokens with \|Δ\| > 0.1 | about 14% | 0 |

- verl reaches bit-identical log-probs by calling vLLM's operators in training. Here training
  runs Megatron's BF16 implementation and the rollout ATOM's FP8 / FP4 kernels; none of the three
  figures drifts over 25 steps, and the training effect is shown above.
- Making both sides batch-invariant leaves |Δ| at 0.045. Giving training ATOM's FP4 MoE and the
  same FP8 points on the linears and the sliding-window KV halves the error in the first layers,
  yet the result stays at 0.043-0.045: any operator that still differs is amplified back to this
  level through flipped expert choices (35-40% of positions in the deep layers). Reaching zero
  takes attention, mHC, the indexer, the compressor and RoPE all computed the same way on both
  sides.

## What a node needs (full-parameter)

Besides its 8 GPUs, each node needs:

- About 2.3 TB of host memory in use (measured during a sync; the nodes have 2.9 TB): the
  routed experts' fp32 master is pinned there (1.09 TB a node, 33.97B parameters a GPU), and the
  trainer's BF16 parameters are parked there during the rollout (0.61 TB a node).
- About 1.1 TB of local NVMe at `OPTSTATE_DIR` for the routed experts' BF16 moments, all read
  and written once a step (135.9 GB each way a GPU). A network file system will not keep up.
- RDMA NICs for NCCL between the nodes. The weight sync stays inside each node.

When a run starts right after the checkpoint was converted or copied, `run_dsv41.sh` first writes
its pages back and drops them from the page cache; other large files left in the page cache slow
the first step the same way.

`site.2node.example.yaml` is a site file for two such nodes. The LoRA examples need one node.

## Preparing the data root

Everything lives under the site's data root, at the same path on every node.

1. The DAPO-Math split (training set and validation sets, under `data/dsv41rl/`):
   `bash examples/run.sh prepare dsv41-flash-fullparam-2node`, which runs
   `../DAPO/tools/prepare_data.py` and then `prepare_data.py`.
2. The checkpoint with BF16 routed experts, from the release (MXFP4 experts), on one GPU of the
   example image: `python3 tools/convert_bf16_experts.py <release> <data_root>/models/DeepSeek-V4.1-Flash-bf16experts`.
3. The DeepSeek-V4-patched Megatron-Core, on a host with docker:
   `bash ../DAPO/dsv41/megatron/build_megatron_dsv4.sh <data_root>/megatron_dsv4`.
4. For the LoRA examples, the release checkpoint itself at `<data_root>/models/DeepSeek-V4.1-Flash`.

## Running

The image is `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b`. From the checkout's root, with
the checkout's ATOM mounted (the rollout needs its DeepSeek-V4.1 changes):

```bash
bash atomrl/examples/run.sh dsv41-flash-fullparam-2node --site site.yaml --atom-src "$PWD"          # 10 steps, judged
bash atomrl/examples/run.sh dsv41-flash-fullparam-2node --site site.yaml --atom-src "$PWD" --full   # 80 steps
bash atomrl/examples/run.sh L1 --site site.1node.yaml --atom-src "$PWD"          # 7 steps, judged at step 6
bash atomrl/examples/run.sh L1 --site site.1node.yaml --atom-src "$PWD" --full   # 25 steps with the evaluation
```

Without `--site`, `run.sh` runs the LoRA examples on this machine with the data root from
`$DATA_ROOT`; `site.1node.example.yaml` is a site file for one node reached over ssh or a
scheduler.

`run_dsv41.sh` is the launcher `run.sh` wraps; it also runs on its own (`CONFIG=... bash
run_dsv41.sh`, with `RAY_ROLE=head|worker|driver` on two nodes) and sets the environment the
configs were measured with: `GPU_MAX_HW_QUEUES=4`, no prefill token graphs, and a 15-minute
limit on ATOM's wake and sync calls. The full-parameter entries also set
`ATOM_NATIVE_GROUP32_BF16=1` (ATOM's dense linears in BF16, for a BF16 rollout as Miles'); set it
yourself when running `run_dsv41.sh` alone for them.

The image's aiter has no `pre_act_hook` in its FlyDSL MoE stage 1, which routed-expert LoRA
needs, so ATOM loads the patched copy in `aiter_patch/` named by `ATOM_AITER_FLYDSL_MOE_KERNELS`
(set by the examples); it can go once aiter carries the hook. When the image's aiter predates
ROCm/aiter#7499, as this image's does, the launcher also puts `aiter_shim/` on `PYTHONPATH` to
provide the `tensor_model_parallel_all_reduce_add` that ATOM's DeepSeek-V4.1 MoE calls.

The `atomrl-dsv41-rl` skill (`atomrl/.claude/skills/atomrl-dsv41-rl/`) covers memory budgets,
switches, correctness checks and known failures for these runs.

## Metrics

- Step: wall-clock time of a step, covering generation, the old-policy pass, the update and the
  weight sync; validation evaluation excluded.
- Response tokens per second per GPU: all response tokens of a step / step time / GPUs, also
  for L2 and F2.
- Validation accuracy: sampled before training on a fixed problem set, several samples a problem.
- Train-inference mismatch: k1, k3 and |Δ| as defined above; with zero-advantage rows skipped
  they cover the trained rows only.
- Entropy (`actor/entropy`): with zero-advantage rows skipped it also covers the trained rows
  only, against every row without the skip, so the two kinds of run cannot be compared on it.

## Failures and fixes

- **A run stalls in the first step's old-policy log-prob pass.** On the ROCm 7.2.4 / Transformer
  Engine 2.15 image, DeepSeek-V4.1's MoE expert grouped GEMM defaults to hipBLASLt's Stream-K
  kernels, which can deadlock there: a few workgroups on one rank never leave the Stream-K fixup
  wait, the other ranks block in the MoE all-to-all, and the job stalls without an error (8 of 69
  single-node LoRA runs). `run_dsv41.sh` therefore defaults to `NVTE_USE_GROUPED_GEMM_TRITON=1`,
  which moves the grouped GEMM to Transformer Engine's Triton kernel so the Stream-K kernel is never
  launched; no run has stalled since (34 runs), profiles show the Stream-K kernel no longer runs,
  and step time stays within about 1% on both LoRA configurations. The full-parameter
  configuration shares the GEMM path and the default. The setting applies to BF16 training with
  `gradient_accumulation_fusion` off, which is how DeepSeek-V4.1 trains.

## Differences from verl and Miles

- LoRA: verl's rollout and training log-probs are bit-identical, these are not; verl's rollout
  is two vLLM DEP4 replicas at 64 concurrent sequences, this one two ATOM TP4 replicas with
  expert parallelism at 512; verl trains on FP4 / FP8 operators, this trains on a BF16 base.
- Full-parameter: TP1 against TP4 in training; master weights and parked trainer weights in host
  memory against NVMe; ATOM against SGLang.
- Rows that train only the samples with a gradient (L2, F2) are reported separately from the
  like-for-like rows.

## Hardware

| Per GPU | MI355X | GB200 | GB300 |
|---|---|---|---|
| HBM | 288 GB | 186 GB | about 278 GB |
| HBM bandwidth | 8 TB/s | 8 TB/s | about 8 TB/s |
| BF16 dense | 2.5 PFLOPS | 2.5 PFLOPS | 2.5 PFLOPS |
| FP8 dense | 5 PFLOPS | 5 PFLOPS | 5 PFLOPS |
| FP4 dense | 10.1 PFLOPS (MXFP4) | 10 PFLOPS (NVFP4) | 15 PFLOPS |
| Scale-up | 8 GPUs a node, 7 Infinity Fabric links x 144 GB/s | NVLink 1.8 TB/s a GPU, 72-GPU domain | NVLink 1.8 TB/s a GPU, 72-GPU domain |

- Sources: [AMD Instinct MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html),
  [NVIDIA GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/),
  [NVIDIA GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72/).
- The NVIDIA figures are the rack or superchip figures divided by the GPU count; NVIDIA lists
  Tensor Core throughput with sparsity, and dense is half. The three BF16 dense peaks are close,
  and the training in both comparisons here is mostly BF16.

## Sources

- verl: the "DAPO training, 25 steps" section of [verl #8403](https://github.com/verl-project/verl/pull/8403).
- Miles: [DeepSeek-V4.1-Flash](https://miles.radixark.com/docs/models/deepseek/deepseek-v4-1-flash),
  sections 3.6, 4.1, 4.4 and 5.
- MI355X: the runs in `measured/`; every number in `report/data/` names its run or public page.
