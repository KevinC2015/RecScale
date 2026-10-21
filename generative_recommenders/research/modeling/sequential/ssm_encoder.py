# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyre-unsafe

"""
Sequential encoder backed by state space model (SSM) blocks from `mamba_ssm`
(https://github.com/state-spaces/mamba), as an alternative backbone to HSTU.

Correctness relies on two properties of this codebase's data layout:
  1. Sequences are left-aligned: valid tokens occupy positions [0, L_i) and
     padding (plus the training target scattered at position L_i) comes after.
  2. SSM blocks are strictly causal (scan plus causal depthwise conv), so the
     output at position t depends only on inputs at positions <= t.
Together these mean outputs at the positions the loss and eval read
([0, L_i)) are unaffected by padding or by the scattered target.

Unlike HSTU, this encoder does not consume timestamps (no relative time
bias); temporal information enters only through item order and the learnable
positional embeddings of the input preprocessor.
"""

from typing import Dict, List, Optional, Tuple, Union

import torch
from generative_recommenders.research.modeling.sequential.embedding_modules import (
    EmbeddingModule,
)
from generative_recommenders.research.modeling.sequential.hstu import HSTUJagged
from generative_recommenders.research.modeling.sequential.input_features_preprocessors import (
    InputFeaturesPreprocessorModule,
)
from generative_recommenders.research.modeling.sequential.output_postprocessors import (
    OutputPostprocessorModule,
)
from generative_recommenders.research.modeling.sequential.utils import (
    get_current_embeddings,
)
from generative_recommenders.research.modeling.similarity_module import (
    SequentialEncoderWithLearnedSimilarityModule,
)
from generative_recommenders.research.rails.similarities.module import SimilarityModule


class MultiLoRALinear(torch.nn.Module):
    """A Linear with `num_adapters` switchable LoRA deltas (loop-LoRA).

    Computes base(x) + up[active](down[active](x)); `active = -1` disables the
    delta. The base weight stays trainable (from-scratch regime, matching the
    HSTU loop-LoRA). Init matches HSTU's LoRAAdapter: kaiming down, zero up,
    so a freshly built model is exactly the no-LoRA model.
    """

    def __init__(self, base: torch.nn.Linear, num_adapters: int, rank: int) -> None:
        super().__init__()
        self.base = base
        self._downs = torch.nn.ModuleList(
            [
                torch.nn.Linear(base.in_features, rank, bias=False)
                for _ in range(num_adapters)
            ]
        )
        self._ups = torch.nn.ModuleList(
            [
                torch.nn.Linear(rank, base.out_features, bias=False)
                for _ in range(num_adapters)
            ]
        )
        for d in self._downs:
            torch.nn.init.kaiming_normal_(d.weight)
        for u in self._ups:
            torch.nn.init.zeros_(u.weight)
        self.active: int = -1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.active >= 0:
            y = y + self._ups[self.active](self._downs[self.active](x))
        return y


class _PreNormResidualBlock(torch.nn.Module):
    """x -> x + mixer(RMSNorm(x)); the standard pre-norm residual wrapper."""

    def __init__(self, d_model: int, mixer: torch.nn.Module, eps: float = 1e-5) -> None:
        super().__init__()
        self._norm = torch.nn.RMSNorm(d_model, eps=eps)
        self._mixer = mixer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self._mixer(self._norm(x))


class _SSMStack(torch.nn.Module):
    """Residual SSM blocks plus a final norm; dense [B, N, D] -> [B, N, D].

    Supports depth recurrence with the same schedule semantics as HSTUJagged:
    `num_preserved` boundary layers per side keep unique weights, while the
    middle `K = len(blocks) - 2 * num_preserved` core layers are applied
    `num_loops` times — "model" order repeats the whole core block,
    "layer" order repeats each layer in place.
    """

    def __init__(
        self,
        d_model: int,
        blocks: List[torch.nn.Module],
        num_loops: int = 1,
        num_preserved: int = 0,
        loop_order: str = "model",
        loop_adapter: str = "none",
        loop_adapter_rank: int = 4,
    ) -> None:
        super().__init__()
        self._blocks = torch.nn.ModuleList(blocks)
        self._final_norm = torch.nn.RMSNorm(d_model, eps=1e-5)
        # Same schedule construction as the HSTU loop transformer, so results
        # between the two backbones are directly comparable.
        K = len(blocks) - 2 * num_preserved
        self._schedule: List[int] = HSTUJagged._build_schedule(
            num_preserved, K, num_loops, loop_order
        )
        # repeat index of each scheduled call (0-based per physical layer);
        # -1 for preserved layers. Equivalent to HSTU's _build_lora_schedule:
        # one distinct adapter per (core layer, loop iteration).
        seen: Dict[int, int] = {}
        self._repeat_schedule: List[int] = []
        for phys in self._schedule:
            is_core = num_preserved <= phys < num_preserved + K
            if is_core:
                self._repeat_schedule.append(seen.get(phys, 0))
                seen[phys] = seen.get(phys, 0) + 1
            else:
                self._repeat_schedule.append(-1)

        # Loop-LoRA: wrap each core block's in/out projections with per-repeat
        # adapters. Only valid for the Mamba mixers built with the non-fused
        # path (out_proj must be a module call; see ssm_encoder docstring).
        self._lora_enabled: bool = loop_adapter == "lora" and num_loops > 1 and K > 0
        if loop_adapter not in ("none", "lora"):
            raise ValueError(f"Unknown loop_adapter {loop_adapter!r}")
        if self._lora_enabled:
            for phys in range(num_preserved, num_preserved + K):
                mixer = blocks[phys]._mixer
                mixer.in_proj = MultiLoRALinear(
                    mixer.in_proj, num_adapters=num_loops, rank=loop_adapter_rank
                )
                mixer.out_proj = MultiLoRALinear(
                    mixer.out_proj, num_adapters=num_loops, rank=loop_adapter_rank
                )

    def _set_active_adapter(self, phys_idx: int, repeat_idx: int) -> None:
        mixer = self._blocks[phys_idx]._mixer
        if isinstance(mixer.in_proj, MultiLoRALinear):
            mixer.in_proj.active = repeat_idx
            mixer.out_proj.active = repeat_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for phys_idx, repeat_idx in zip(self._schedule, self._repeat_schedule):
            if self._lora_enabled:
                self._set_active_adapter(phys_idx, repeat_idx)
            x = self._blocks[phys_idx](x)
        return self._final_norm(x)


def _build_mixer(
    layer: str,
    d_model: int,
    d_state: int,
    d_conv: int,
    expand: int,
    headdim: int,
    chunk_size: int,
    layer_idx: int,
    force_unfused: bool = False,
) -> torch.nn.Module:
    if layer == "Mamba2":
        import mamba_ssm.modules.mamba2 as _mamba2_mod
        from mamba_ssm.modules.mamba2 import Mamba2

        try:
            import causal_conv1d  # noqa: F401

            has_causal_conv1d = True
        except ImportError:
            has_causal_conv1d = False
        if force_unfused:
            # The non-fused branch hands causal_conv1d a split view of the
            # in_proj output; its kernel requires strides divisible by 8, and
            # our d_in_proj (2*expand*d + 2*d_state + nheads) is not at recsys
            # dims. Clearing the module global routes that branch to the
            # upstream-supported plain nn.Conv1d fallback (same math). Fused
            # (non-LoRA) mixers never read this symbol.
            _mamba2_mod.causal_conv1d_fn = None
        return Mamba2(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            chunk_size=chunk_size,
            layer_idx=layer_idx,
            # The fused path hard-requires the causal_conv1d extension; the
            # non-fused path falls back to a plain depthwise conv without it.
            # Loop-LoRA also requires the non-fused path: the fused kernel
            # consumes out_proj.weight directly, so the adapter on out_proj
            # would be silently skipped.
            use_mem_eff_path=has_causal_conv1d and not force_unfused,
        )
    elif layer == "Mamba3":
        from mamba_ssm.modules.mamba3 import Mamba3

        return Mamba3(
            d_model=d_model,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            chunk_size=chunk_size,
            is_mimo=False,
            layer_idx=layer_idx,
        )
    raise ValueError(f"Unknown SSM layer {layer!r}, expected 'Mamba2' or 'Mamba3'")


class SSMSequentialEncoder(SequentialEncoderWithLearnedSimilarityModule):
    """Drop-in alternative to HSTU with Mamba-2/Mamba-3 (SISO) blocks.

    Exposes the same interface the trainer relies on: forward() producing
    per-position embeddings (dense or jagged), encode() producing the current
    state, get_item_embeddings(), debug_str(), and an `_embedding_module`
    attribute (used by the local negatives sampler).
    """

    def __init__(
        self,
        max_sequence_len: int,
        max_output_len: int,
        embedding_dim: int,
        num_blocks: int,
        embedding_module: EmbeddingModule,
        similarity_module: SimilarityModule,
        input_features_preproc_module: InputFeaturesPreprocessorModule,
        output_postproc_module: OutputPostprocessorModule,
        layer: str = "Mamba2",
        d_state: int = 128,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        chunk_size: int = 64,
        num_loops: int = 1,
        num_preserved: int = 0,
        loop_order: str = "model",
        loop_adapter: str = "none",
        loop_adapter_rank: int = 4,
        verbose: bool = True,
    ) -> None:
        super().__init__(ndp_module=similarity_module)
        lora_enabled = loop_adapter == "lora" and num_loops > 1
        if lora_enabled and layer != "Mamba2":
            raise ValueError(
                "loop_adapter='lora' is only validated for layer='Mamba2' "
                "(the adapter interception relies on Mamba2's non-fused path)."
            )

        self._embedding_dim: int = embedding_dim
        self._item_embedding_dim: int = embedding_module.item_embedding_dim
        self._max_sequence_length: int = max_sequence_len
        self._embedding_module: EmbeddingModule = embedding_module
        self._input_features_preproc: InputFeaturesPreprocessorModule = (
            input_features_preproc_module
        )
        self._output_postproc: OutputPostprocessorModule = output_postproc_module
        self._layer: str = layer
        self._num_blocks: int = num_blocks
        self._d_state: int = d_state
        self._headdim: int = headdim
        self._num_loops: int = num_loops
        self._num_preserved: int = num_preserved
        self._loop_order: str = loop_order
        self._loop_adapter: str = loop_adapter
        self._loop_adapter_rank: int = loop_adapter_rank
        # As in HSTU's loop transformer: num_blocks counts the looped core
        # layers; num_preserved unique layers are added on each side.
        num_physical = 2 * num_preserved + num_blocks
        self._stack = _SSMStack(
            d_model=embedding_dim,
            blocks=[
                _PreNormResidualBlock(
                    d_model=embedding_dim,
                    mixer=_build_mixer(
                        layer=layer,
                        d_model=embedding_dim,
                        d_state=d_state,
                        d_conv=d_conv,
                        expand=expand,
                        headdim=headdim,
                        chunk_size=chunk_size,
                        layer_idx=i,
                        force_unfused=lora_enabled,
                    ),
                )
                for i in range(num_physical)
            ],
            num_loops=num_loops,
            num_preserved=num_preserved,
            loop_order=loop_order,
            loop_adapter=loop_adapter,
            loop_adapter_rank=loop_adapter_rank,
        )
        self._verbose: bool = verbose

    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self._embedding_module.get_item_embeddings(item_ids)

    def debug_str(self) -> str:
        tag = "m2" if self._layer == "Mamba2" else "m3"
        s = f"{tag}-b{self._num_blocks}-ds{self._d_state}-hd{self._headdim}"
        if self._num_loops > 1 or self._num_preserved > 0:
            s += f"-p{self._num_preserved}r{self._num_loops}{self._loop_order[0]}"
        if self._loop_adapter == "lora" and self._num_loops > 1:
            s += f"-lora{self._loop_adapter_rank}"
        return s

    def generate_user_embeddings(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
        return_jagged: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        [B, N] -> [B, N, D], or (sum_i N_i, D) when return_jagged, with rows
        following the offsets of past_lengths (matching HSTU's contract).
        """
        past_lengths, user_embeddings, _ = self._input_features_preproc(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=past_payloads,
        )

        user_embeddings = self._stack(user_embeddings)  # [B, N, D], dense

        if return_jagged:
            x_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(past_lengths)
            user_embeddings = torch.ops.fbgemm.dense_to_jagged(
                user_embeddings, [x_offsets]
            )[0]
        return self._output_postproc(user_embeddings), None

    def forward(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
        batch_id: Optional[int] = None,
        return_jagged: bool = False,
    ) -> torch.Tensor:
        encoded_embeddings, _ = self.generate_user_embeddings(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=past_payloads,
            return_jagged=return_jagged,
        )
        return encoded_embeddings

    def encode(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Returns [B, D] embeddings at the last valid position (for eval)."""
        encoded_seq_embeddings, _ = self.generate_user_embeddings(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=past_payloads,
        )  # [B, N, D]
        return get_current_embeddings(
            lengths=past_lengths, encoded_embeddings=encoded_seq_embeddings
        )
