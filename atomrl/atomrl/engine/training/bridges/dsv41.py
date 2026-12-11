# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4.1 on the ``megatron_native`` engine.

V4.1 is not a ``GPTModel`` and does not need to be one. Its non-expert weights
are ~16 GB in BF16, so every data-parallel rank holds them whole (TP=1), and
only the MoE is Megatron's: expert-parallel alltoall and grouped GEMMs
(``models.deepseek_v41.megatron_moe``). The rest of a pipeline stage is the
release-checked PyTorch backbone (``models.deepseek_v41.model.DSV41Stage``),
loaded straight from the released FP8 / FP4 checkpoint, with the ~98 GB Engram
tables mapped from the checkpoint file in host memory. ``DSV41MegatronModel``
gives it what Megatron's pipeline schedule calls.

Trained: everything except the routed experts (FP4 in the release, and ATOM
cannot take them in a weight sync), the indexers (no gradient reaches what is
a discrete top-k; left trainable, weight decay alone would move them), the
router's expert bias and the Engram tables, which are not parameters. With
``megatron_cfg.dsv41_lora`` only LoRA adapters train (``models.deepseek_v41.lora``).
"""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

FROZEN = (".ffn.layer.experts.", ".attn.indexer.")


def is_dsv41(hf: dict) -> bool:
    """The released config.json (``model_type`` ``deepseek_v41``, the language
    model under ``text_config``) or that ``text_config`` itself."""
    types = (hf.get("model_type"), (hf.get("text_config") or {}).get("model_type"))
    if any(str(t or "").lower().startswith("deepseek_v41") for t in types):
        return True
    return any("deepseekv41" in str(a).lower() for a in hf.get("architectures") or [])


def language_config(hf: dict) -> dict:
    return hf.get("text_config", hf)


def build_dsv41_config(
    hf: dict,
    ec: dict,
    *,
    tp: int,
    pp: int,
    cp: int,
    ep: int,
    etp: int,
    sp: bool,
    max_tokens_per_gpu: int = 0,
    deterministic: bool = True,
) -> Any:
    """The ``TransformerConfig`` the MoE layers and Megatron's schedule read.

    ``dsv4_mode`` is what makes the DSv4-patched p2p exchange the 4-D shape of
    the stream crossing a stage boundary (``[b, s, hc, d + 2]``, see
    ``pack_stream``). ``deterministic`` (the engine's default) matters as much
    as for DSv4: without it the MoE's combine sums in a different order every
    run, and on slice B two forwards of the same batch differ by 0.28 in mean
    token log-prob, the training forward from the log-prob one by a PPO-KL of
    0.03; with it both are exactly 0.
    """
    from atomrl.engine.training.bridges.dsv4 import _require_dsv4_megatron
    from atomrl.engine.training.megatron_base_engine import moe_dispatcher_kwargs
    from atomrl.models.deepseek_v41.config import DSV41Config
    from atomrl.models.deepseek_v41.megatron_moe import moe_config

    if (tp, cp, etp) != (1, 1, 1):
        raise NotImplementedError(
            f"DeepSeek-V4.1 replicates its non-expert weights over data parallelism: "
            f"tp, cp and etp must be 1, got {tp}, {cp}, {etp}"
        )
    _require_dsv4_megatron()
    cfg = DSV41Config.from_hf(hf)
    if cfg.n_layers % pp:
        raise ValueError(f"{cfg.n_layers} layers do not split evenly over PP {pp}")
    overrides = {
        "dsv4_mode": True,
        "dsv4_hc_mult": cfg.hc_mult,
        "freeze_e_score_correction_bias": True,
        "deterministic_mode": deterministic,
        "gradient_accumulation_fusion": False,
        "perform_initialization": False,
        "moe_permute_fusion": bool(ec.get("moe_permute_fusion", False)),
        **moe_dispatcher_kwargs(
            ec, tp=tp, cp=cp, sp=sp, max_tokens_per_gpu=max_tokens_per_gpu
        ),
    }
    return moe_config(cfg, ep=ep, pp=pp, **overrides)


def stage_layers(n_layers: int, pp: int, pp_rank: int) -> tuple[int, int]:
    per = n_layers // pp
    return pp_rank * per, (pp_rank + 1) * per


@functools.cache
def megatron_model_class() -> type:
    """``DSV41MegatronModel``, defined on first use so that importing this
    module (every engine does, through ``model_specs``) needs no Megatron."""
    from megatron.core.enums import ModelType
    from megatron.core.transformer.module import MegatronModule

    class DSV41MegatronModel(MegatronModule):
        """One pipeline stage of V4.1 in ``GPTModel``'s place.

        ``forward`` takes the packed microbatch ``_pp_forward_model`` builds,
        ``[1, tokens]``. V4.1 attention reads a tensor row as one sequence, so a
        microbatch of several sequences (``cu_seqlens``, PP=1 only) runs as a
        ``[b, longest]`` batch, each right-padded; everything V4.1 computes is
        causal, so a sequence's tokens never see its padding. The last stage
        returns the fp32 hidden states ``[1, tokens, dim]`` its head projects
        (``output_head``: the engine takes the log-probs from them a chunk at a
        time), any other the stream for the next stage, whose input the schedule
        hands over with ``set_input_tensor``.
        """

        def __init__(self, config, stage):
            super().__init__(config=config)
            self.stage = stage
            self.model_type = ModelType.encoder_or_decoder
            self.pre_process, self.post_process = stage.pre_process, stage.post_process
            self.share_embeddings_and_output_weights = False
            self.input_tensor = None

        def set_input_tensor(self, input_tensor):
            if isinstance(input_tensor, (list, tuple)):
                input_tensor = input_tensor[0]
            self.input_tensor = input_tensor

        def forward(
            self,
            input_ids,
            position_ids=None,
            attention_mask=None,
            packed_seq_params=None,
            **_,
        ):
            from atomrl.models.deepseek_v41 import ops

            # the engine's log-prob pass runs the model in eval mode
            with ops.forward_only(not self.training):
                return self._forward(input_ids, packed_seq_params)

        def _forward(self, input_ids, packed_seq_params):
            stream = None if self.pre_process else self.input_tensor
            cu = getattr(packed_seq_params, "cu_seqlens_q", None)
            if cu is None or cu.numel() <= 2:
                return self.stage(input_ids, stream, return_hidden=self.post_process)
            if not (self.pre_process and self.post_process):
                raise NotImplementedError(
                    "V4.1 runs several sequences per microbatch only at PP=1"
                )
            spans = list(zip(cu[:-1].tolist(), cu[1:].tolist()))
            rows = input_ids.new_zeros(
                len(spans), max(end - start for start, end in spans)
            )
            for b, (start, end) in enumerate(spans):
                rows[b, : end - start] = input_ids[0, start:end]
            hidden = self.stage(rows, None, return_hidden=True)
            return torch.cat(
                [hidden[b, : end - start] for b, (start, end) in enumerate(spans)]
            ).unsqueeze(0)

        def _adapters(self) -> dict:
            return {
                n: p for n, p in self.state_dict(keep_vars=True).items() if ".lora" in n
            }

        def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
            """With LoRA, the adapters alone, replicated over data parallelism: the base is the
            release, loaded again at start, and with the routed experts it is ~1.1 TB in BF16.
            """
            if getattr(self.stage, "lora_spec", None) is None:
                return super().sharded_state_dict(prefix, sharded_offsets, metadata)
            _no_routed_adapters(self.stage, "a checkpoint")
            from megatron.core.transformer import utils

            return utils.make_sharded_tensors_for_checkpoint(
                self._adapters(), prefix, sharded_offsets=sharded_offsets
            )

        def load_state_dict(self, state_dict, strict=True):
            """With LoRA, a state is the adapters (see `sharded_state_dict`); the base stays."""
            if getattr(self.stage, "lora_spec", None) is None:
                return super().load_state_dict(state_dict, strict)
            _no_routed_adapters(self.stage, "a checkpoint")
            own, given = set(self._adapters()), set(state_dict)
            if strict and own != given:
                raise RuntimeError(
                    f"LoRA state mismatch: missing {sorted(own - given)[:4]}, unexpected {sorted(given - own)[:4]}"
                )
            return super().load_state_dict(state_dict, strict=False)

    return DSV41MegatronModel


def _no_routed_adapters(stage, what: str) -> None:
    """Routed-expert adapters train, but nothing takes them yet: ATOM applies no adapter to its
    FP4 MoE, and each EP rank holds its own experts' adapters under the same local names.
    """
    from atomrl.models.deepseek_v41.lora import ROUTED_EXPERTS

    spec = getattr(stage, "lora_spec", None)
    if spec is not None and ROUTED_EXPERTS in spec.targets:
        raise NotImplementedError(
            f"{what} of LoRA on {ROUTED_EXPERTS} is not supported yet"
        )


def quant_points(ec: dict):
    """``QuantPoints`` from ``megatron_cfg.dsv41_quant_points`` (field -> bool);
    unset fields keep the release's defaults."""
    from atomrl.models.deepseek_v41.model import QuantPoints

    return QuantPoints(**dict(ec.get("dsv41_quant_points") or {}))


def engram_token_map(model_dir: str, cfg) -> torch.Tensor:
    from transformers import PreTrainedTokenizerFast

    from atomrl.models.deepseek_v41.engram import build_compressed_token_map

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(model_dir, "tokenizer.json")
    )
    lookup, size = build_compressed_token_map(tokenizer)
    if size != cfg.engram_compressed_vocab_size:
        raise ValueError(
            f"the tokenizer compresses to {size} ids, the config says {cfg.engram_compressed_vocab_size}"
        )
    return torch.tensor(lookup)


def expert_replica_plans(
    spec: dict | None,
    tfcfg,
    start: int,
    end: int,
    *,
    lora: bool,
    routed_lora: bool = False,
) -> dict:
    """`megatron_cfg.dsv41_expert_replicas` as a replica plan for each of this stage's layers that
    its counts call for (`megatron_moe.plan_layers`); {} when it is not set."""
    if not spec:
        return {}
    if not lora:
        raise ValueError(
            "dsv41_expert_replicas copies frozen experts: it needs dsv41_lora"
        )
    if routed_lora:
        raise ValueError(
            "dsv41_expert_replicas copies frozen experts, and LoRA on ffn.experts trains the experts"
        )
    import json

    from atomrl.models.deepseek_v41.megatron_moe import plan_layers

    with open(spec["counts"]) as f:
        counts = {int(k): v for k, v in json.load(f).items() if start <= int(k) < end}
    plans = plan_layers(
        counts,
        tfcfg.expert_model_parallel_size,
        int(spec["slots"]),
        float(spec.get("min_imbalance", 1.0)),
    )
    print(
        f"dsv41 expert replicas: {spec['slots']} a rank on layers {sorted(plans)}",
        flush=True,
    )
    return plans


def build_dsv41_model(engine, hf: dict, tfcfg) -> torch.nn.Module:
    """This rank's stage, on its GPU, loaded from the release at ``engine.model_name``."""
    from megatron.core import parallel_state as mpu

    from atomrl.models.deepseek_v41 import lora, ops
    from atomrl.models.deepseek_v41.config import DSV41Config
    from atomrl.models.deepseek_v41.convert import load_released
    from atomrl.models.deepseek_v41.lora import ROUTED_EXPERTS, LoRASpec
    from atomrl.models.deepseek_v41.megatron_moe import megatron_ffn
    from atomrl.models.deepseek_v41.model import DSV41Stage

    ec = engine.engine_config
    if engine._r3_enabled:
        raise NotImplementedError("DeepSeek-V4.1 has no routing replay yet")
    cfg = DSV41Config.from_hf(hf)
    pp, pp_rank = (
        mpu.get_pipeline_model_parallel_world_size(),
        mpu.get_pipeline_model_parallel_rank(),
    )
    start, end = stage_layers(cfg.n_layers, pp, pp_rank)
    quant = quant_points(ec)
    recompute = ec.get("recompute_granularity") == "full"
    recompute_parts = bool(ec.get("dsv41_recompute_parts", True))
    ops.DETERMINISTIC_KV_GRAD = bool(ec.get("dsv41_deterministic_kv_grad", False))
    ops.STABLE_TOPK = bool(ec.get("dsv41_stable_topk", True))
    ops.LOGPROB_ATTENTION = str(ec.get("dsv41_logprob_attention") or "reference")
    ops.compile_hc_split(bool(ec.get("dsv41_compile_hc", False)))
    ops.BF16_GEMM = bool(ec.get("dsv41_bf16_gemm", False))
    ops.SPARSE_ATTENTION_KERNEL = bool(ec.get("dsv41_sparse_attention_kernel", False))
    ops.MHC_KERNEL = bool(ec.get("dsv41_mhc_kernel", False))
    if ops.LOGPROB_ATTENTION not in ("reference", "atom"):
        raise ValueError(
            f"dsv41_logprob_attention must be reference or atom, got {ops.LOGPROB_ATTENTION!r}"
        )
    ops.LOGPROB_MHC = str(ec.get("dsv41_logprob_mhc") or "reference")
    if ops.LOGPROB_MHC not in ("reference", "atom"):
        raise ValueError(
            f"dsv41_logprob_mhc must be reference or atom, got {ops.LOGPROB_MHC!r}"
        )
    token_map = (
        engram_token_map(engine.model_name, cfg)
        if cfg.engram_layout_layer_ids
        else None
    )
    lora_spec = LoRASpec.from_config(ec.get("dsv41_lora"))
    replicas = expert_replica_plans(
        ec.get("dsv41_expert_replicas"),
        tfcfg,
        start,
        end,
        lora=lora_spec is not None,
        routed_lora=lora_spec is not None and ROUTED_EXPERTS in lora_spec.targets,
    )
    stage = DSV41Stage(
        cfg,
        start,
        end,
        token_map=token_map,
        quant=quant,
        recompute=recompute,
        ffn=megatron_ffn(tfcfg, replicas),
        engram_on_host=True,
        recompute_parts=recompute_parts,
    )
    device = torch.device("cuda", torch.cuda.current_device())
    stage.to(device)
    # read and dequantized on the GPU: a rank's FP4 experts are ~70 GB of BF16 at EP=8
    report = load_released(stage, engine.model_name, device=device)
    for name, p in stage.named_parameters():
        if any(part in name for part in FROZEN):
            p.requires_grad_(False)
    spec = LoRASpec.from_config(ec.get("dsv41_lora"))
    if spec is not None:
        lora.attach(stage, spec)
    trained = sum(p.numel() for p in stage.parameters() if p.requires_grad)
    held = sum(p.numel() for p in stage.parameters())
    # print, not the logger: in a Ray training actor an INFO record goes to the last-resort
    # handler, which drops it (see `_mem_diag_begin`), and this is what says how a run trained.
    lora_note = (
        "none"
        if spec is None
        else (
            f"rank {spec.rank} alpha {spec.alpha:g} on {','.join(spec.targets)} of "
            + (
                "every layer"
                if spec.layers is None
                else f"layers [{spec.layers[0]}, {spec.layers[1]})"
            )
            + f" (graph from layer {stage.grad_from}), weight sync sends "
            + ("merged base weights" if spec.merge else "the adapters")
        )
    )
    recompute_note = (
        ("each layer, then each part" if recompute_parts else "each layer")
        if recompute
        else "off"
    )
    print(
        f"MegatronNativeEngine[{engine._rank()}]: DeepSeek-V4.1 layers [{start}, {end}) of {cfg.n_layers}, "
        f"{report['loaded']} tensors loaded, {report['mapped']} engram tables mapped from {engine.model_name} | "
        f"{held / 1e9:.2f}B params here, {trained / 1e9:.2f}B trained | ep={engine._ep} pp={pp} "
        f"recompute={recompute_note} quant={quant} | LoRA {lora_note} | sparse-attention kv grad="
        + ("sorted (deterministic)" if ops.DETERMINISTIC_KV_GRAD else "atomic")
        + " | top-k ties "
        + ("to the lowest index" if ops.STABLE_TOPK else "as torch.topk picks")
        + f" | log-prob sparse attention={ops.LOGPROB_ATTENTION} mhc={ops.LOGPROB_MHC}"
        + (
            " | sparse attention through the Triton kernels"
            if ops.SPARSE_ATTENTION_KERNEL
            else ""
        )
        + (" | mHC through the Triton kernels" if ops.MHC_KERNEL else "")
        + (" | hc split compiled" if ops._HC_SPLIT_COMPILED is not None else "")
        + (" | bf16 GEMMs for the compressor and head" if ops.BF16_GEMM else ""),
        flush=True,
    )
    return megatron_model_class()(tfcfg, stage)


def output_head(engine) -> torch.Tensor:
    """The last stage's head [vocab, dim], which its hidden states go through."""
    return engine.module.stage.head.weight


def checkpoint_names(name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    """A ``DSV41MegatronModel`` parameter as the released checkpoint names it
    (what ATOM's weight updater takes), split where Megatron fuses."""
    name = name.removeprefix("module.").removeprefix("stage.")
    if ".ffn.layer." not in name:
        return [(name, tensor)]
    block, rest = name.split(".ffn.layer.", 1)
    if rest == "router.weight":
        return [(f"{block}.ffn.gate.weight", tensor)]
    if rest == "shared_experts.linear_fc1.weight":
        gate, up = tensor.chunk(2)
        return [
            (f"{block}.ffn.shared_experts.w1.weight", gate),
            (f"{block}.ffn.shared_experts.w3.weight", up),
        ]
    if rest == "shared_experts.linear_fc2.weight":
        return [(f"{block}.ffn.shared_experts.w2.weight", tensor)]
    raise KeyError(f"{name}: no checkpoint name for this MoE parameter")


def _trained(module) -> list[tuple[str, torch.Tensor]]:
    """What a weight sync sends under the release's names: the trained parameters; with LoRA,
    the adapted base weights with their adapters merged in, or the adapters themselves.
    """
    from atomrl.models.deepseek_v41 import lora

    stage = getattr(module, "stage", module)
    spec = getattr(stage, "lora_spec", None)
    _no_routed_adapters(stage, "a weight sync")
    if spec is not None and not spec.merge:
        return lora.adapters(module)
    if spec is not None:
        return [
            pair
            for name, w in lora.merged(module)
            for pair in checkpoint_names(name, w)
        ]
    return [
        pair
        for name, p in module.named_parameters()
        if p.requires_grad
        for pair in checkpoint_names(name, p.detach())
    ]


def export_dsv41(engine, **_) -> Iterator[tuple[str, torch.Tensor]]:
    """The trained parameters of the whole model under their checkpoint names (see
    `_trained`), one tensor at a time, on every rank: each stage's in turn, broadcast over
    the PP group (a stage's names are already the model's layer numbers).
    Collective: every rank must drain it."""
    from megatron.core import parallel_state as mpu

    local = _trained(engine.module)
    pp = mpu.get_pipeline_model_parallel_world_size()
    if pp == 1:
        yield from local
        return
    group, rank = (
        mpu.get_pipeline_model_parallel_group(),
        mpu.get_pipeline_model_parallel_rank(),
    )
    meta: list = [None] * pp
    dist.all_gather_object(
        meta, [(k, tuple(t.shape), t.dtype) for k, t in local], group=group
    )
    mine = dict(local)
    for src in range(pp):
        root = dist.get_global_rank(group, src)
        for name, shape, dtype in meta[src]:
            t = (
                mine[name].contiguous()
                if src == rank
                else torch.empty(shape, dtype=dtype, device="cuda")
            )
            dist.broadcast(t, src=root, group=group)
            yield name, t
