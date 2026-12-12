# DeepSeek-V4.1-Flash RL on MI355X

GRPO on DeepSeek-V4.1-Flash with AtomRL: the native Megatron engine trains, colocated ATOM
replicas roll out, and the trained weights reach ATOM zero-copy every step. The full-parameter
examples follow the algorithm and workload of Miles' DSv4.1 page (16 GB300, 672 s a step); the
LoRA examples those of verl #8403's LoRA RL run (8 GB200, 315.6 s a step).

## Full-parameter GRPO, two nodes

| Example | Config | Step time (median) | Held-out accuracy, steps 0 / 40 / 80 |
|---|---|---|---|
| `dsv41-flash-fullparam-2node` | `configs/grpo_dsv41_flash_fullparam_2node.yaml` | 161.0 s | 0.496 / 0.663 / 0.771 |
| `dsv41-flash-fullparam-zeroadv-2node` | the same + `algorithm.skip_zero_advantage=true` | ~153 s | 0.492 / 0.674 / 0.764 |

16 MI355X on two nodes, 80 steps of DAPO-Math (16 prompts x 8 responses, 2K responses with
thinking), held-out set of 256 problems x 4 samples. The second row skips the GRPO groups whose
responses all score the same: with no KL term they give no gradient. A 10-step check of each on
another pair of nodes gave 167.5 s and 152.9 s (steps 3-10).

The layout: PP2 x EP8 training with full recompute; the routed experts' Adam steps from streamed
state, the fp32 master in host memory and the BF16 moments on local NVMe; the trainer's parameters
parked in host memory during the rollout; two TP8 ATOM replicas with CUDA graphs for decode and
BF16 weights; routing replayed from the rollout (R3).

Each node needs, besides its 8 GPUs:

- ~2.3 TB of host memory in use (measured during a sync; the nodes have 2.9 TB): the routed
  experts' fp32 master is pinned there (1.09 TB a node, 33.97B parameters a GPU), and the
  trainer's BF16 parameters are parked there during the rollout (0.61 TB a node).
- ~1.1 TB of local NVMe at `OPTSTATE_DIR` for the routed experts' BF16 moments, all read and
  written once a step (135.9 GB each way a GPU). A network file system will not keep up.
- RDMA NICs for NCCL between the nodes. The weight sync stays inside each node.

`site.2node.example.yaml` is a site file for two such nodes.

## LoRA DAPO, one node

| Example | Config | Step time (steps 2-6) | vs verl #8403 | Held-out accuracy, steps 0 / 25 |
|---|---|---|---|---|
| `dsv41-flash-lora-routed-1node` (`L1`) | `configs/dapo_dsv41_flash_lora_routed_1node.yaml` | 210.6 s | 1.50x | 0.512 / 0.675 |
| `dsv41-flash-lora-routed-zeroadv-1node` (`L2`) | `configs/dapo_dsv41_flash_lora_routed_zeroadv_1node.yaml` | 117.5 s | 2.69x | 0.515 / 0.674 |

8 MI355X on one node against verl #8403's LoRA RL run (Megatron Lite on 2 x 4 GB200, 315.6 s a
step over 25 steps, held-out accuracy 0.492 -> 0.689), with its algorithm and workload: 128
prompts x 8 responses and one optimizer step a step, prompts and responses up to 2048 tokens with
thinking, DAPO's clipping and token-mean loss, no KL or entropy term, LoRA rank 32 / alpha 32 on
layers 20-39 covering the attention, the shared expert and the routed experts. The step time is
the mean of steps 2-6 over three 7-step runs (210.4-210.9 s and 117.2-118.2 s); the accuracy
comes from a separate 25-step run of each, on 128 held-out problems x 8 samples. The second row
leaves the GRPO groups whose responses all score the same out of the old-policy log-prob pass and
the update: without a KL or entropy term they give no gradient, and the loss is still normalized
over the whole batch. `measured/lora_runs.csv` and `measured/lora_steps.csv` hold every run and
step.

The layout: PP1 x EP8 training with full recompute, rows packed to 10,240 tokens a pass (20,480
for the log-prob pass); two TP4 ATOM replicas with expert parallelism, colocated, keeping their
weights in host memory while asleep; the adapters sent unmerged every step to ATOM's native LoRA.
On the routed experts the adapter follows verl: the factor on the model-width side is one per
layer, shared by the experts, and the one on the expert side is each expert's own.

## Preparing the data root

Everything lives under the site's data root, at the same path on every node.

1. The DAPO-Math split (training set and held-out sets, under `data/dsv41rl/`):
   `bash examples/run.sh prepare dsv41-flash-fullparam-2node`, which runs
   `../DAPO/tools/prepare_data.py` and then `prepare_data.py`.
2. The checkpoint with BF16 routed experts, from the release (MXFP4 experts), on one GPU of the
   example image: `python3 tools/convert_bf16_experts.py <release> <data_root>/models/DeepSeek-V4.1-Flash-bf16experts`.
3. The DeepSeek-V4-patched Megatron-Core, on a host with docker:
   `bash ../DAPO/dsv41/megatron/build_megatron_dsv4.sh <data_root>/megatron_dsv4`.
4. For the LoRA examples, the release checkpoint itself at `<data_root>/models/DeepSeek-V4.1-Flash`.

## Running

From the checkout's root, with the checkout's ATOM mounted (the rollout needs its DeepSeek-V4.1
changes):

```bash
bash atomrl/examples/run.sh dsv41-flash-fullparam-2node --site site.yaml --atom-src "$PWD"          # 10 steps, judged
bash atomrl/examples/run.sh dsv41-flash-fullparam-2node --site site.yaml --atom-src "$PWD" --full   # 80 steps
bash atomrl/examples/run.sh L1 --site site.1node.yaml --atom-src "$PWD"          # 7 steps, judged at step 6
bash atomrl/examples/run.sh L1 --site site.1node.yaml --atom-src "$PWD" --full   # 25 steps with the evaluation
```

The LoRA examples need one node; without `--site`, `run.sh` runs them on this machine with the
data root from `$DATA_ROOT`. `site.1node.example.yaml` is a site file for one node reached over
ssh or a scheduler.

`run_dsv41.sh` is the launcher `run.sh` wraps; it also runs on its own (`CONFIG=... bash
run_dsv41.sh`, with `RAY_ROLE=head|worker|driver` on two nodes) and sets the environment the
configs were measured with: `GPU_MAX_HW_QUEUES=4` (at 8, a colocated ATOM and the training ranks
open more hardware queues a GPU than the scheduler maps, and the training kernels lose about 30%
of their time), no prefill token graphs, and a 15-minute limit on ATOM's wake and sync calls. The
full-parameter entries also set `ATOM_NATIVE_GROUP32_BF16=1` (ATOM's dense linears in BF16, for
a BF16 rollout as Miles'); set it yourself when running `run_dsv41.sh` alone for them. When the
image's aiter predates ROCm/aiter#7499 (the 261209b image's does), the launcher also puts
`aiter_shim/` on `PYTHONPATH`: its `usercustomize.py` gives aiter the
`tensor_model_parallel_all_reduce_add` that ATOM's DeepSeek-V4.1 MoE calls.
