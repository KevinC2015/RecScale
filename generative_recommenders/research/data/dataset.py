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

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch


def _parse_csr(column: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Parses a column of comma-separated numbers into (values, offsets) CSR arrays.

    Row i spans values[offsets[i] : offsets[i + 1]]. Floats (e.g. Amazon ratings
    like "5.0") are truncated to int64, matching the behavior of the previous
    eval()-per-sample loader, which built int64 tensors from the parsed numbers.
    """
    rows: List[np.ndarray] = []
    lengths = np.empty(len(column), dtype=np.int64)
    for i, s in enumerate(column.values):
        # np.fromstring handles both "1,2,3" and single-element "7".
        row = np.fromstring(str(s), dtype=np.float64, sep=",").astype(np.int64)
        rows.append(row)
        lengths[i] = len(row)
    offsets = np.zeros(len(column) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    values = (
        np.concatenate(rows) if rows else np.empty((0,), dtype=np.int64)
    )
    return values, offsets


class DatasetV2(torch.utils.data.Dataset):
    """In reverse chronological order.

    Sequences are parsed from the CSV exactly once at construction into flat
    int64 arrays with CSR offsets; __getitem__ only slices, pads and converts
    to tensors. The previous implementation ran eval() on three string columns
    per sample per epoch, which dominated DataLoader worker time.
    """

    def __init__(
        self,
        ratings_file: str,
        padding_length: int,
        ignore_last_n: int,  # used for creating train/valid/test sets
        shift_id_by: int = 0,
        chronological: bool = False,
        sample_ratio: float = 1.0,
    ) -> None:
        """
        Args:
            csv_file (string): Path to the csv file.
        """
        super().__init__()

        ratings_frame: pd.DataFrame = pd.read_csv(
            ratings_file,
            delimiter=",",
        )
        self._padding_length: int = padding_length
        self._ignore_last_n: int = ignore_last_n
        self._shift_id_by: int = shift_id_by
        self._chronological: bool = chronological
        self._sample_ratio: float = sample_ratio

        self._user_ids: np.ndarray = ratings_frame.user_id.values
        self._item_ids, self._offsets = _parse_csr(ratings_frame.sequence_item_ids)
        self._ratings, ratings_offsets = _parse_csr(ratings_frame.sequence_ratings)
        self._timestamps, ts_offsets = _parse_csr(ratings_frame.sequence_timestamps)
        assert np.array_equal(self._offsets, ratings_offsets), (
            "sequence_item_ids and sequence_ratings have different lengths."
        )
        assert np.array_equal(self._offsets, ts_offsets), (
            "sequence_item_ids and sequence_timestamps have different lengths."
        )

    def __len__(self) -> int:
        return len(self._user_ids)

    # pyrefly: ignore [bad-override-param-name]
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        user_id = self._user_ids[idx]
        begin, end = self._offsets[idx], self._offsets[idx + 1]
        if self._ignore_last_n > 0:
            end = max(begin, end - self._ignore_last_n)

        item_ids = self._item_ids[begin:end]
        ratings = self._ratings[begin:end]
        timestamps = self._timestamps[begin:end]

        if self._sample_ratio < 1.0:
            kept = (
                torch.rand((end - begin,), dtype=torch.float32).numpy()
                < self._sample_ratio
            )
            item_ids = item_ids[kept]
            ratings = ratings[kept]
            timestamps = timestamps[kept]

        if self._shift_id_by > 0:
            item_ids = item_ids + self._shift_id_by

        # The last event is the target; everything before it is history.
        target_ids = int(item_ids[-1]) if len(item_ids) > 0 else 0
        target_ratings = int(ratings[-1]) if len(ratings) > 0 else 0
        target_timestamps = int(timestamps[-1]) if len(timestamps) > 0 else 0
        historical_ids = item_ids[:-1]
        historical_ratings = ratings[:-1]
        historical_timestamps = timestamps[:-1]

        max_seq_len = self._padding_length - 1
        history_length = min(len(historical_ids), max_seq_len)

        def _truncate_or_pad_seq(y: np.ndarray) -> np.ndarray:
            y_len = len(y)
            if y_len < max_seq_len:
                out = np.zeros((max_seq_len,), dtype=np.int64)
                if self._chronological:
                    out[:y_len] = y
                else:
                    # Reverse chronological: newest first, zero-padded at the end.
                    out[:y_len] = y[::-1]
                return out
            if self._chronological:
                return np.ascontiguousarray(y[-max_seq_len:])
            return np.ascontiguousarray(y[::-1][:max_seq_len])

        historical_ids = _truncate_or_pad_seq(historical_ids)
        historical_ratings = _truncate_or_pad_seq(historical_ratings)
        historical_timestamps = _truncate_or_pad_seq(historical_timestamps)

        ret = {
            "user_id": user_id,
            "historical_ids": torch.from_numpy(historical_ids),
            "historical_ratings": torch.from_numpy(historical_ratings),
            "historical_timestamps": torch.from_numpy(historical_timestamps),
            "history_lengths": history_length,
            "target_ids": target_ids,
            "target_ratings": target_ratings,
            "target_timestamps": target_timestamps,
        }
        # pyrefly: ignore [bad-return]
        return ret
