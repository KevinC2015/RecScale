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

from typing import Optional

import gin
import torch
from generative_recommenders.research.modeling.sequential.embedding_modules import (
    EmbeddingModule,
)
from generative_recommenders.research.modeling.sequential.hstu import HSTU
from generative_recommenders.research.modeling.sequential.input_features_preprocessors import (
    InputFeaturesPreprocessorModule,
)
from generative_recommenders.research.modeling.sequential.output_postprocessors import (
    OutputPostprocessorModule,
)
from generative_recommenders.research.modeling.sequential.ssm_encoder import (
    SSMSequentialEncoder,
)
from generative_recommenders.research.modeling.similarity_module import (
    SequentialEncoderWithLearnedSimilarityModule,
)
from generative_recommenders.research.rails.similarities.module import SimilarityModule


@gin.configurable
def hstu_encoder(
    max_sequence_length: int,
    max_output_length: int,
    embedding_module: EmbeddingModule,
    similarity_module: SimilarityModule,
    input_preproc_module: InputFeaturesPreprocessorModule,
    output_postproc_module: OutputPostprocessorModule,
    activation_checkpoint: bool,
    verbose: bool,
    num_blocks: int = 2,
    num_heads: int = 1,
    dqk: int = 64,
    dv: int = 64,
    linear_dropout_rate: float = 0.0,
    attn_dropout_rate: float = 0.0,
    normalization: str = "rel_bias",
    linear_config: str = "uvqk",
    linear_activation: str = "silu",
    concat_ua: bool = False,
    enable_relative_attention_bias: bool = True,
    autocast_dtype: str = "",
    num_loops: int = 1,
    num_preserved: int = 0,
    loop_order: str = "model",
    loop_adapter: str = "none",
    loop_adapter_rank: int = 4,
) -> SequentialEncoderWithLearnedSimilarityModule:
    # "" keeps full precision; "bfloat16" / "float16" wrap the HSTU layers in
    # torch.autocast. Validate metrics parity before enabling in production runs.
    _AUTOCAST_DTYPES = {
        "": None,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if autocast_dtype not in _AUTOCAST_DTYPES:
        raise ValueError(
            f"Unknown hstu_encoder.autocast_dtype {autocast_dtype!r}, "
            f"expected one of {sorted(_AUTOCAST_DTYPES)}"
        )
    resolved_autocast_dtype: Optional[torch.dtype] = _AUTOCAST_DTYPES[autocast_dtype]
    return HSTU(
        embedding_module=embedding_module,
        similarity_module=similarity_module,  # pyre-ignore [6]
        input_features_preproc_module=input_preproc_module,
        output_postproc_module=output_postproc_module,
        max_sequence_len=max_sequence_length,
        max_output_len=max_output_length,
        embedding_dim=embedding_module.item_embedding_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        attention_dim=dqk,
        linear_dim=dv,
        linear_dropout_rate=linear_dropout_rate,
        attn_dropout_rate=attn_dropout_rate,
        linear_config=linear_config,
        linear_activation=linear_activation,
        normalization=normalization,
        concat_ua=concat_ua,
        enable_relative_attention_bias=enable_relative_attention_bias,
        verbose=verbose,
        autocast_dtype=resolved_autocast_dtype,
        num_loops=num_loops,
        num_preserved=num_preserved,
        loop_order=loop_order,
        loop_adapter=loop_adapter,
        loop_adapter_rank=loop_adapter_rank,
    )


@gin.configurable
def ssm_encoder(
    max_sequence_length: int,
    max_output_length: int,
    embedding_module: EmbeddingModule,
    similarity_module: SimilarityModule,
    input_preproc_module: InputFeaturesPreprocessorModule,
    output_postproc_module: OutputPostprocessorModule,
    verbose: bool,
    layer: str = "Mamba2",
    num_blocks: int = 8,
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
) -> SequentialEncoderWithLearnedSimilarityModule:
    return SSMSequentialEncoder(
        max_sequence_len=max_sequence_length,
        max_output_len=max_output_length,
        embedding_dim=embedding_module.item_embedding_dim,
        num_blocks=num_blocks,
        embedding_module=embedding_module,
        similarity_module=similarity_module,  # pyre-ignore [6]
        input_features_preproc_module=input_preproc_module,
        output_postproc_module=output_postproc_module,
        layer=layer,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
        headdim=headdim,
        chunk_size=chunk_size,
        num_loops=num_loops,
        num_preserved=num_preserved,
        loop_order=loop_order,
        loop_adapter=loop_adapter,
        loop_adapter_rank=loop_adapter_rank,
        verbose=verbose,
    )


@gin.configurable
def get_sequential_encoder(
    module_type: str,
    max_sequence_length: int,
    max_output_length: int,
    embedding_module: EmbeddingModule,
    interaction_module: SimilarityModule,
    input_preproc_module: InputFeaturesPreprocessorModule,
    output_postproc_module: OutputPostprocessorModule,
    verbose: bool,
    activation_checkpoint: bool = False,
) -> SequentialEncoderWithLearnedSimilarityModule:
    if module_type == "HSTU":
        return hstu_encoder(
            max_sequence_length=max_sequence_length,
            max_output_length=max_output_length,
            embedding_module=embedding_module,
            similarity_module=interaction_module,
            input_preproc_module=input_preproc_module,
            output_postproc_module=output_postproc_module,
            activation_checkpoint=activation_checkpoint,
            verbose=verbose,
        )
    elif module_type in ("Mamba2", "Mamba3"):
        return ssm_encoder(
            max_sequence_length=max_sequence_length,
            max_output_length=max_output_length,
            embedding_module=embedding_module,
            similarity_module=interaction_module,
            input_preproc_module=input_preproc_module,
            output_postproc_module=output_postproc_module,
            verbose=verbose,
            layer=module_type,
        )
    raise ValueError(f"Unsupported module_type {module_type}")
