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

from dataclasses import dataclass
from typing import List

import pandas as pd
import torch
from generative_recommenders.research.data.dataset import DatasetV2
from generative_recommenders.research.data.preprocessor import get_common_preprocessors


@dataclass
class RecoDataset:
    """Leave-two-out split: train drops the last 2 items per user, the
    validation target is the second-to-last item, and the test target is the
    last item. val_dataset drives early stopping; eval_dataset (test) is used
    exactly once, after training."""

    max_sequence_length: int
    num_unique_items: int
    max_item_id: int
    all_item_ids: List[int]
    train_dataset: torch.utils.data.Dataset
    val_dataset: torch.utils.data.Dataset
    eval_dataset: torch.utils.data.Dataset


def get_reco_dataset(
    dataset_name: str,
    max_sequence_length: int,
    chronological: bool,
    # Not supported: only 1.0 is accepted. Kept for API compatibility with train_fn.
    positional_sampling_ratio: float = 1.0,
) -> RecoDataset:
    if positional_sampling_ratio != 1.0:
        raise ValueError(
            f"positional_sampling_ratio={positional_sampling_ratio} is not supported "
            "(only 1.0); earlier versions silently ignored it."
        )
    if dataset_name == "ml-20m":
        dp = get_common_preprocessors()[dataset_name]
        train_dataset = DatasetV2(
            ratings_file=dp.output_format_csv(),
            padding_length=max_sequence_length + 1,  # target
            ignore_last_n=2,
            chronological=chronological,
        )
        val_dataset = DatasetV2(
            ratings_file=dp.output_format_csv(),
            padding_length=max_sequence_length + 1,  # target
            ignore_last_n=1,
            chronological=chronological,
        )
        eval_dataset = DatasetV2(
            ratings_file=dp.output_format_csv(),
            padding_length=max_sequence_length + 1,  # target
            ignore_last_n=0,
            chronological=chronological,
        )
    elif dataset_name in (
        "amzn-books",
        "amzn-electronics",
        "amzn-movies-tv",
        "amzn-cds-vinyl",
    ):
        dp = get_common_preprocessors()[dataset_name]
        train_dataset = DatasetV2(
            ratings_file=dp.output_format_csv(),
            padding_length=max_sequence_length + 1,  # target
            ignore_last_n=2,
            shift_id_by=1,  # [0..n-1] -> [1..n]
            chronological=chronological,
        )
        val_dataset = DatasetV2(
            ratings_file=dp.output_format_csv(),
            padding_length=max_sequence_length + 1,  # target
            ignore_last_n=1,
            shift_id_by=1,  # [0..n-1] -> [1..n]
            chronological=chronological,
        )
        eval_dataset = DatasetV2(
            ratings_file=dp.output_format_csv(),
            padding_length=max_sequence_length + 1,  # target
            ignore_last_n=0,
            shift_id_by=1,  # [0..n-1] -> [1..n]
            chronological=chronological,
        )
    else:
        raise ValueError(f"Unknown dataset {dataset_name}")

    if dataset_name == "ml-20m":
        items = pd.read_csv(dp.processed_item_csv(), delimiter=",")
        expected_max_item_id = dp.expected_max_item_id()
        assert expected_max_item_id is not None
        # Same ids, in the same (file) order, as the former iterrows() loop.
        all_item_ids = [int(x) for x in items["movie_id"].tolist()]
        max_item_id = dp.expected_max_item_id()
        for x in all_item_ids:
            assert x > 0, "x in all_item_ids should be positive"
    else:
        # expected_max_item_id is not set for Amazon datasets.
        max_item_id = dp.expected_num_unique_items()
        assert max_item_id is not None, (
            f"item count unavailable for {dataset_name}; run "
            "get_common_preprocessors()[dataset_name].preprocess_rating() first"
        )
        all_item_ids = [x + 1 for x in range(max_item_id)]

    return RecoDataset(
        max_sequence_length=max_sequence_length,
        num_unique_items=dp.expected_num_unique_items(),  # pyre-ignore [6]
        max_item_id=max_item_id,  # pyre-ignore [6]
        all_item_ids=all_item_ids,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        eval_dataset=eval_dataset,
    )
