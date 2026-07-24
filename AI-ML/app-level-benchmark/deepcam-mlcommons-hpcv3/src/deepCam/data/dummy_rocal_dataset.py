# The MIT License (MIT)
#
# Modifications Copyright (c) 2020-2023 NVIDIA CORPORATION. All rights reserved.
# Modifications Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import os
import sys
import numpy as np
import torch
from .common import get_datashapes


class DummyRocalDataloader(object):

    def __init__(self, root_dir, prefix_data, prefix_label, statsfile,
                 batchsize, file_list_data=None, file_list_label=None,
                 num_threads=1, device=torch.device("cpu"),
                 num_shards=1, shard_id=0,
                 shuffle_mode=False, oversampling_factor=1,
                 is_validation=False,
                 lazy_init=False, transpose=True, augmentations=[],
                 use_mmap=True, use_odirect=False, read_gpu=False, seed=333, **kwargs):

        # read filenames first
        self.batchsize = batchsize
        self.device = device
        self.transpose = transpose
        self.num_shards = num_shards
        self.shard_id = shard_id
        self.is_validation = is_validation
        self.data_shape, self.label_shape = get_datashapes()

        # set sizes to match DALI dummy loader
        self.global_size = 121266 if not self.is_validation else 15158
        self.local_size = self.global_size // self.num_shards
        self.epoch_size = self.global_size


    @property
    def shapes(self):
        return self.data_shape, self.label_shape


    def __iter__(self):
        num_steps = self.local_size // self.batchsize
        for _ in range(num_steps):
            if self.transpose:
                data = torch.ones(self.batchsize, 16, 768, 1152,
                                  device=self.device, dtype=torch.float32)
            else:
                data = torch.ones(self.batchsize, 768, 1152, 16,
                                  device=self.device, dtype=torch.float32)
            label = torch.zeros(self.batchsize, 768, 1152,
                                device=self.device, dtype=torch.int64)
            yield data, label, ""
