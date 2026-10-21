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

from typing import Optional, Tuple

import gin
import torch


@gin.configurable
def create_data_loader(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    world_size: int,
    rank: int,
    shuffle: bool,
    prefetch_factor: int = 4,
    num_workers: Optional[int] = 8,
    drop_last: bool = False,
) -> Tuple[
    Optional[torch.utils.data.distributed.DistributedSampler[torch.utils.data.Dataset]],
    torch.utils.data.DataLoader,
]:
    if shuffle:
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=0,
            drop_last=drop_last,
        )
    else:
        sampler = None
    num_workers = num_workers or 0
    use_workers = num_workers > 0
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        # shuffle=True, cannot use with sampler
        num_workers=num_workers,
        sampler=sampler,
        # PyTorch rejects prefetch_factor / persistent_workers without workers.
        prefetch_factor=prefetch_factor if use_workers else None,
        # Keep workers alive across epochs instead of restarting them at every iter().
        persistent_workers=use_workers,
        # fork is safe here: workers only run CPU code (DatasetV2.__getitem__) and
        # never touch CUDA. It avoids re-importing the training stack per worker.
        multiprocessing_context="fork" if use_workers else None,
        pin_memory=torch.cuda.is_available(),
    )
    return sampler, data_loader
