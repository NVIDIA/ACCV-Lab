# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Type definitions and enumerations for the video decoder module.
"""

from enum import Enum
from typing import NamedTuple


class GopRef(NamedTuple):
    """Lightweight reference to GOP data in shared memory for DataLoader IPC.

    Get a separate reference from :meth:`SharedGopStore.lookup` or
    :meth:`SharedGopStore.put` for each delivery. Direct construction is
    unsupported because it does not acquire a pin.

    Multiprocessing queues transfer a pinned reference to the recipient. The
    main process calls :meth:`SharedGopStore.get_batch` to open zero-copy numpy
    views and release the pins. Standard :mod:`pickle` raises :exc:`pickle.PicklingError`
    on a pinned reference. Unpinned references serialize as metadata.

    Attributes:
        shm_name: POSIX SharedMemory name for the data block.
        data_size: Number of bytes of the serialized GOP bundle.
        first_frame_id: First frame index covered by this GOP.
        gop_len: Number of frames in this GOP.

    Example:

        Ref to Sample: `packages/on_demand_video_decoder/samples/SampleSharedGopStore.py` — end-to-end usage of
        :class:`GopRef` with :class:`SharedGopStore` across DataLoader workers.
    """

    shm_name: str
    data_size: int
    first_frame_id: int
    gop_len: int


class Codec(Enum):
    """
    Video codec enumeration matching CUDA Video Codec SDK codec IDs.

    These values correspond to cudaVideoCodec enum values used by
    the underlying NVIDIA hardware decoder.
    """

    h264 = 4
    hevc = 8
    av1 = 11
