# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Materialize target vocabulary shards for a replicated draft."""

import torch
from torch import nn

from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)


def replicate_vocab(
    draft: nn.Module, target: nn.Module
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Replace shared modules, preserving tied weights and per-layer MTP aliases."""
    shared = {
        m
        for m in target.modules()
        if isinstance(m, VocabParallelEmbedding) and m.tp_size > 1
    }
    copies: dict[nn.Module, nn.Module] = {}
    params: dict[nn.Parameter, nn.Parameter] = {}
    for name, layer in list(draft.named_modules(remove_duplicate=False)):
        if not isinstance(layer, VocabParallelEmbedding) or layer not in shared:
            continue
        if layer not in copies:
            if (
                not isinstance(layer.quant_method, UnquantizedEmbeddingMethod)
                or layer.num_added_embeddings
            ):
                raise ValueError(
                    "Replicated draft TP requires unquantized shared vocabulary "
                    "weights without added tokens"
                )
            kwargs = (
                {"bias": layer.bias is not None}
                if isinstance(layer, ParallelLMHead)
                else {}
            )
            with torch.device(layer.weight.device):
                replica = type(layer)(
                    layer.num_embeddings,
                    layer.embedding_dim,
                    params_dtype=layer.weight.dtype,
                    padding_size=layer.padding_size,
                    **kwargs,
                )
            for key, param in layer.named_parameters(recurse=False):
                setattr(replica, key, params.setdefault(param, getattr(replica, key)))
            copies[layer] = replica
        draft.set_submodule(name, copies[layer])
    return [(replica, source) for source, replica in params.items()]
