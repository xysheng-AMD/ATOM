# DeepSeek-V4.1-Flash RL on MI355X

GRPO on DeepSeek-V4.1-Flash with AtomRL: the native Megatron engine trains, colocated ATOM
replicas roll out, and the trained weights reach ATOM zero-copy every step. The full-parameter
examples follow the algorithm and workload of Miles' DSv4.1 page (16 GB300, 672 s a step).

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

## Preparing the data root

Everything lives under the site's data root, at the same path on every node.

1. The DAPO-Math split (training set and held-out sets, under `data/dsv41rl/`):
   `bash examples/run.sh prepare dsv41-flash-fullparam-2node`, which runs
   `../DAPO/tools/prepare_data.py` and then `prepare_data.py`.
2. The checkpoint with BF16 routed experts, from the release (MXFP4 experts), on one GPU of the
   example image: `python3 tools/convert_bf16_experts.py <release> <data_root>/models/DeepSeek-V4.1-Flash-bf16experts`.
3. The DeepSeek-V4-patched Megatron-Core, on a host with docker:
   `bash ../DAPO/dsv41/megatron/build_megatron_dsv4.sh <data_root>/megatron_dsv4`.

## Running

From the checkout's root, with the checkout's ATOM mounted (the rollout needs its DeepSeek-V4.1
changes):

```bash
bash atomrl/examples/run.sh dsv41-flash-fullparam-2node --site site.yaml --atom-src "$PWD"          # 10 steps, judged
bash atomrl/examples/run.sh dsv41-flash-fullparam-2node --site site.yaml --atom-src "$PWD" --full   # 80 steps
```

`run_dsv41.sh` is the launcher `run.sh` wraps; it also runs on its own (`CONFIG=... bash
run_dsv41.sh`, with `RAY_ROLE=head|worker|driver` on two nodes) and sets the environment the
configs were measured with: `GPU_MAX_HW_QUEUES=4` (at 8, a colocated ATOM and the training ranks
open more hardware queues a GPU than the scheduler maps, and the training kernels lose about 30%
of their time), no prefill token graphs, and a 15-minute limit on ATOM's wake and sync calls. The
full-parameter entries also set `ATOM_NATIVE_GROUP32_BF16=1` (ATOM's dense linears in BF16, for
a BF16 rollout as Miles'); set it yourself when running `run_dsv41.sh` alone for them.
