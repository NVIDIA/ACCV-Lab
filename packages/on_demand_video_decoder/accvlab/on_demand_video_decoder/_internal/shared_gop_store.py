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
SharedGopStore: Cross-process shared GOP store backed by POSIX SharedMemory.

Workers pin serialized GOP bundles and pass lightweight :class:`GopRef`
references through the DataLoader IPC queue. The main process calls
:meth:`SharedGopStore.get_batch` to open zero-copy numpy views and
release the corresponding pins.

Synchronization uses file-based locking (``flock``) which works across
``spawn``'d DataLoader workers (unlike ``multiprocessing.Lock``).

Usage::

    # Main process -- create before spawning DataLoader workers
    store = SharedGopStore.create(capacity=120, store_id=0)

    # Worker -- attach to existing store
    store = SharedGopStore.attach(capacity=120, store_id=0)
    ref = store.lookup(video_path, frame_id)
    if ref is None:
        data = load_from_disk(...)
        ref = store.put(video_path, first_frame_id, gop_len, data)
    # Pass ``ref`` (lightweight) through DataLoader IPC queue

    # Main process -- read the batch in input order
    arrays = store.get_batch(refs)

    # Main process -- shutdown
    store.cleanup()
"""

import fcntl
import hashlib
import mmap
import operator
import os
import tempfile
import threading
import time
import weakref
from bisect import bisect_left
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from multiprocessing import shared_memory
from multiprocessing.reduction import ForkingPickler
from multiprocessing.util import ForkAwareThreadLock
from pickle import PicklingError
from typing import List, Optional, Sequence

import numpy as np

from .types import GopRef

# ---------------------------------------------------------------------------
# Metadata table layout
# ---------------------------------------------------------------------------

# 96 bytes per entry -- fits in L1 cache for capacity < 500 (< 48 KB total).
ENTRY_DTYPE = np.dtype(
    [
        ('video_path_hash', np.uint64),  # deterministic MD5 hash of video_path
        ('first_frame_id', np.int32),  # first frame ID of this GOP
        ('gop_len', np.int32),  # number of frames in this GOP
        ('data_size', np.int32),  # actual GOP data size in bytes
        ('state', np.uint8),  # 0=FREE, 1=USED
        ('_pad', np.uint8),
        ('pins', np.uint16),  # outstanding queued references, protected by flock
        ('access_tick', np.int64),  # monotonic counter for LRU ordering
        ('shm_name', 'S64'),  # SharedMemory name for the data block
    ]
)

_STATE_FREE = np.uint8(0)
_STATE_USED = np.uint8(1)
_MAX_PINS = np.iinfo(ENTRY_DTYPE['pins']).max

# SharedMemory name prefix used for GOP data blocks.
_SHM_PREFIX = "gs"

# Private key to prevent direct instantiation of SharedGopStore.
# Mirrors the pattern used by ``CachedGopDecoder`` in ``_internal/decoder.py``.
_CREATION_KEY = object()


def _reset_process_state():
    # A raw fork inherits the parent thread's bookkeeping but not ownership of its pins.
    global _PROCESS_PID, _HELD_LOCKS
    _PROCESS_PID = os.getpid()
    _HELD_LOCKS = threading.local()


_reset_process_state()
os.register_at_fork(after_in_child=_reset_process_state)


@lru_cache(maxsize=4096)
def _hash_video_path(video_path: str) -> np.uint64:
    """Deterministic uint64 hash for a video path string.

    Uses MD5 (truncated to 8 bytes) instead of Python's built-in ``hash()``,
    because ``hash()`` uses a per-process random seed when
    ``PYTHONHASHSEED != 0``, which breaks cross-process consistency with
    ``spawn``'d DataLoader workers.
    """
    digest = hashlib.md5(video_path.encode()).digest()[:8]
    return np.uint64(int.from_bytes(digest, 'little'))


class _ClosedStoreError(RuntimeError):
    pass


class _PinnedName(str):
    """One hand-off pin. DataLoader may rebuild GopRef from its four fields."""

    _state = "pending"
    _issuer = None

    def __new__(cls, value):
        name = super().__new__(cls, value)
        name._owner_pid = _PROCESS_PID  # Set on issuance and again on unpickle.
        return name

    def _owns_pending_pin(self) -> bool:
        return self._owner_pid == _PROCESS_PID and self._state == "pending"

    def __deepcopy__(self, memo):
        # Copies of a GopRef in one batch share its single hand-off.
        return self

    def __reduce__(self):
        if self._state == "opened":
            return str, (str(self),)
        raise PicklingError("Cannot pickle a pinned GopRef. Send it through a multiprocessing queue.")

    def _reduce_for_ipc(self):
        # Queue.put can return before its feeder serializes this object. Keep
        # the sender's pin until every queued alias has released the object.
        if self._state == "opened" or not self._adjust_pin(1):
            return str, (str(self),)
        return type(self), (str(self),), {"_location": self._location}

    def __del__(self):
        # Cache warm-ups and references discarded during batch deduplication.
        if hasattr(self, "_location") and self._owns_pending_pin():
            self._adjust_pin(-1)

    def _adjust_pin(self, change: int) -> bool:
        capacity, store_id, slot = self._location
        # A fork-inherited file descriptor shares the parent's flock.
        store = self._issuer if self._owner_pid == _PROCESS_PID else None
        if store is not None and store._lock_fd is not None:
            try:
                return store._adjust_pin(self, slot, change)
            except _ClosedStoreError:
                pass  # The worker closed its handle while this queued reference was waiting.
        try:
            if os.stat(f"/dev/shm/gs_meta_{store_id}").st_size != capacity * ENTRY_DTYPE.itemsize:
                raise FileNotFoundError(str(self))
            store = SharedGopStore.attach(capacity, store_id)
        except FileNotFoundError:
            if change > 0:
                raise
            return False
        try:
            return store._adjust_pin(self, slot, change)
        finally:
            store.close()


ForkingPickler.register(_PinnedName, _PinnedName._reduce_for_ipc)


class SharedGopStore:
    """Cross-process shared GOP store backed by POSIX SharedMemory.

    Stores serialized GOP bundles in per-GOP SharedMemory blocks.  A small
    SharedMemory block holds the metadata table (index).  File-based
    locking (``flock``) provides cross-process safety under ``spawn`` mode.

    **Capacity sizing:** Allow one slot per distinct GOP with an outstanding
    pin, including references held by workers and queued batches. A new GOP
    raises ``BufferError`` when all slots are pinned. After the main process
    opens the batch, its views remain readable for the duration of decoding.
    Writers can reclaim a retired, unpinned GOP before the next batch opens.

    Note:
        Do not instantiate this class directly.
        Use :meth:`create` (main process, before spawning workers) or
        :meth:`attach` (worker processes) instead — these factories
        manage shared-memory creation and tear-down correctly.

    Args:
        capacity: Maximum number of GOPs to cache.
        store_id: Unique identifier (typically ``LOCAL_RANK``).
        _create: Internal flag -- use :meth:`create` / :meth:`attach`.

    Raises:
        RuntimeError: If called directly instead of via :meth:`create` /
            :meth:`attach`.
    """

    def __init__(self, capacity: int, store_id: int, _create: bool, *, _key=None):
        if _key is not _CREATION_KEY:
            raise RuntimeError(
                "SharedGopStore cannot be instantiated directly. "
                "Use SharedGopStore.create() (main process) or "
                "SharedGopStore.attach() (workers) instead."
            )
        capacity = operator.index(capacity)
        if capacity <= 0:
            raise ValueError("SharedGopStore capacity must be positive")
        store_id = operator.index(store_id)
        self.capacity = capacity
        self.store_id = store_id
        self._is_creator = _create
        self._pid = _PROCESS_PID
        self._cleaned_up = False

        # --- Metadata SharedMemory ---
        meta_name = f"gs_meta_{store_id}"
        meta_size = capacity * ENTRY_DTYPE.itemsize
        if _create:
            _cleanup_stale_shm(meta_name)
            # A crashed owner may not have journalled all payloads. Scan only at
            # ownership boundaries, never on the per-batch path.
            _purge_payloads(store_id, include_staging=True)
            self._meta_shm = shared_memory.SharedMemory(name=meta_name, create=True, size=meta_size)
            # Zero-initialize all entries (state=FREE)
            np.frombuffer(self._meta_shm.buf, dtype=np.uint8)[:] = 0
        else:
            try:
                self._meta_shm = shared_memory.SharedMemory(name=meta_name, create=False)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"SharedGopStore with store_id={store_id} not found. "
                    f"Call SharedGopStore.create() in the main process first."
                )

        self._entries = np.ndarray(capacity, dtype=ENTRY_DTYPE, buffer=self._meta_shm.buf)

        # --- File-based lock (works across spawn'd processes) ---
        self._lock_path = f"/dev/shm/gs_lock_{store_id}"
        if _create:
            with open(self._lock_path, 'w'):
                pass
        # This inode also journals retired names for consumers and writers to reclaim.
        self._lock_fd = os.open(self._lock_path, os.O_RDWR | os.O_APPEND)
        self._local_lock = ForkAwareThreadLock()

        # --- Monotonic tick counter in a tiny SharedMemory ---
        tick_name = f"gs_tick_{store_id}"
        buckets = 1 << (max(64, min(capacity, 4096)) - 1).bit_length()
        if _create:
            _cleanup_stale_shm(tick_name)
            self._tick_shm = shared_memory.SharedMemory(name=tick_name, create=True, size=8 * (1 + buckets))
            # Keep delayed references distinct across successive stores with the same ID.
            np.frombuffer(self._tick_shm.buf, dtype=np.int64)[0] = time.monotonic_ns()
        else:
            self._tick_shm = shared_memory.SharedMemory(name=tick_name, create=False)
        self._tick_arr = np.ndarray(1, dtype=np.int64, buffer=self._tick_shm.buf)
        self._versions = (
            np.ndarray(buckets, dtype=np.uint64, buffer=self._tick_shm.buf, offset=8)
            if self._tick_shm.size == 8 * (1 + buckets)
            else None
        )
        self._bucket_mask = buckets - 1
        self._by_video = {}
        self._views = weakref.WeakValueDictionary()
        self._max_retired = min(capacity, 32)
        self._next_retirement_check = 0
        self._min_record_size = len(f"{_SHM_PREFIX}_{store_id}_0_0\n")

        # --- Stats (per-process, not shared) ---
        self._hits = 0
        self._misses = 0
        self._puts = 0
        self._evictions = 0

    # ------------------------------------------------------------------ #
    #  Factory class methods
    # ------------------------------------------------------------------ #

    @classmethod
    def create(cls, capacity: int, store_id: int = 0) -> 'SharedGopStore':
        """Allocate a new store.  Call from main process before spawning workers.

        Args:
            capacity: Max number of GOPs to cache.
            store_id: Unique identifier (typically ``LOCAL_RANK``).
        """
        return cls(capacity=capacity, store_id=store_id, _create=True, _key=_CREATION_KEY)

    @classmethod
    def attach(cls, capacity: int, store_id: int = 0) -> 'SharedGopStore':
        """Attach to an existing store.  Call from worker processes.

        Raises:
            FileNotFoundError: If the store has not been created yet.
        """
        return cls(capacity=capacity, store_id=store_id, _create=False, _key=_CREATION_KEY)

    # ------------------------------------------------------------------ #
    #  Locking helpers (flock)
    # ------------------------------------------------------------------ #

    @contextmanager
    def _locked(self):
        # The queue feeder can run on a second thread. A discarded reference can
        # also release a pin while this thread already holds the store's flock.
        held = getattr(_HELD_LOCKS, "store_ids", ())
        if self.store_id in held:
            if self._lock_fd is None:
                raise _ClosedStoreError("SharedGopStore is closed")
            yield
            return
        with self._local_lock:
            fd = self._lock_fd
            if fd is None:
                raise _ClosedStoreError("SharedGopStore is closed")
            store_ids = (*held, self.store_id)
            fcntl.flock(fd, fcntl.LOCK_EX)
            _HELD_LOCKS.store_ids = store_ids
            try:
                yield
            finally:
                _HELD_LOCKS.store_ids = held
                fcntl.flock(fd, fcntl.LOCK_UN)

    def _next_tick(self) -> int:
        """Increment the shared tick counter while holding the store lock."""
        self._tick_arr[0] += 1
        return int(self._tick_arr[0])

    # ------------------------------------------------------------------ #
    #  Worker API
    # ------------------------------------------------------------------ #

    def lookup(self, video_path: str, frame_id: int, *, pin: bool = True) -> Optional[GopRef]:
        """Look up the GOP containing *frame_id*. Return ``None`` on a miss.

        By default the reference pins its GOP until opened or dropped. Sending an
        unopened reference through a multiprocessing queue reserves a pin for
        each delivery. Each recipient opens its reference with :meth:`get_batch`
        or :meth:`read`.
        Use ``pin=False`` for a cache-only probe.
        """
        vp_hash = _hash_video_path(video_path)
        with self._locked():
            rows = self._entries
            slots = self._video_slots(vp_hash)
            if len(slots) >= 128:
                slot = self._dense_lookup(vp_hash, slots, frame_id)
            else:
                for slot, first, size in slots:
                    if first <= frame_id < first + size:
                        break
                else:
                    slot = None
            if slot is not None:
                rows['access_tick'][slot] = self._next_tick()
                ref = self._acquire_ref(slot, pin)
                self._hits += 1
                return ref
            self._misses += 1
            return None

    def _acquire_ref(self, slot: int, pin: bool) -> GopRef:
        """Acquire a reference while holding the store lock."""
        entry = self._entries[slot]
        name = entry['shm_name'].decode()
        if pin:
            pins = int(entry['pins'])
            if pins == _MAX_PINS:
                raise OverflowError("SharedGopStore: too many outstanding references to one GOP")
            name = _PinnedName(name)
            name._issuer = self
            entry['pins'] = pins + 1
            name._location = (self.capacity, self.store_id, slot)
        return GopRef(name, int(entry['data_size']), int(entry['first_frame_id']), int(entry['gop_len']))

    def put(
        self, video_path: str, first_frame_id: int, gop_len: int, data: np.ndarray, *, pin: bool = True
    ) -> GopRef:
        """Store a serialized GOP bundle and return a :class:`GopRef`.

        Both a new insertion and a cache hit pin the returned reference by default.
        Raises ``BufferError`` if all slots have outstanding references.
        """
        vp_hash = _hash_video_path(video_path)
        with self._locked():
            hit = self._exact_slot(vp_hash, first_frame_id, gop_len)
            if hit is not None:
                self._entries['access_tick'][hit] = self._next_tick()
                return self._acquire_ref(hit, pin)

            # Avoid staging a payload that cannot enter the pool. Other workers
            # can acquire pins during the unlocked copy, so recheck at publication.
            if self._entries['pins'].all() and self._entries['state'].all():
                raise BufferError(f"SharedGopStore: all slots are pinned (capacity={self.capacity})")

        # Construct an unpublished payload without serializing every worker's memcpy
        # behind the store lock. A consumer cannot see a partially written packet.
        raw = memoryview(data)
        raw = raw.cast('B') if raw.c_contiguous else memoryview(data.tobytes())
        size = raw.nbytes
        if not size:
            raise ValueError("SharedGopStore: empty GOP payload")
        fd, stage = tempfile.mkstemp(prefix=f"gsp_{self.store_id}_", dir="/dev/shm")
        try:
            try:
                while raw:
                    written = os.write(fd, raw)
                    if not written:
                        raise OSError("SharedGopStore: short tmpfs write")
                    raw = raw[written:]
            finally:
                os.close(fd)

            with self._locked():
                hit = self._exact_slot(vp_hash, first_frame_id, gop_len)
                if hit is not None:
                    self._entries['access_tick'][hit] = self._next_tick()
                    return self._acquire_ref(hit, pin)
                slot = self._find_free_or_evict()
                entry = self._entries[slot]
                retired = bytes(entry['shm_name']) if entry['state'] == _STATE_USED else None
                old_hash = int(entry['video_path_hash']) if retired is not None else None
                tick = self._next_tick()
                name = f"{_SHM_PREFIX}_{self.store_id}_{tick}_{first_frame_id}"
                new = (vp_hash, first_frame_id, gop_len, size, _STATE_FREE, 0, 0, tick, name.encode())
                # Prepare/validate the whole record before touching the published row.
                record = np.array(new, dtype=ENTRY_DTYPE)
                if retired is not None and tick >= self._next_retirement_check:
                    # Each eviction advances the shared tick. Until this budget
                    # expires all writers combined can retire at most this many names.
                    pending = os.fstat(self._lock_fd).st_size // self._min_record_size
                    if pending >= self._max_retired:
                        self._unlink_orphans()
                        pending = 0
                    self._next_retirement_check = tick + self._max_retired - pending
                os.replace(stage, f"/dev/shm/{name}")
                stage = None
                key = int(vp_hash)
                previous_version = self._invalidate_index(key, old_hash)
                if retired is not None:
                    line = retired + b'\n'
                    # Hide the old row before retiring its name or overwriting any field.
                    entry['state'] = _STATE_FREE
                    try:
                        try:
                            n = os.write(self._lock_fd, line)
                        except OSError:
                            entry['state'] = _STATE_USED
                            raise
                        if n != len(line):
                            os.ftruncate(self._lock_fd, os.fstat(self._lock_fd).st_size - n)
                            entry['state'] = _STATE_USED
                            raise OSError("SharedGopStore: short retirement journal write")
                    except BaseException:
                        os.unlink(f"/dev/shm/{name}")
                        raise
                    self._evictions += 1
                self._entries[slot] = record
                entry['state'] = _STATE_USED  # Publish the complete row.
                ref = self._acquire_ref(slot, pin)
                self._publish_index(slot, key, ref.first_frame_id, ref.gop_len, previous_version)
                self._puts += 1
                return ref
        finally:
            if stage is not None:
                os.unlink(stage)

    def _dense_lookup(self, vp_hash, slots, frame_id):
        # Keep ranges in slot order: the lowest matching slot wins on overlap.
        key = int(vp_hash)
        cached = self._by_video.get(key)
        bounds = cached[2] if cached is not None else None
        if bounds is None:
            indices = np.fromiter((row[0] for row in slots), dtype=np.intp, count=len(slots))
            starts = self._entries["first_frame_id"][indices]
            ends = np.add(starts, self._entries["gop_len"][indices], dtype=np.int64)
            bounds = (starts, ends)
            if cached is not None:
                self._by_video[key] = (cached[0], slots, bounds)
        starts, ends = bounds
        hits = (starts <= frame_id) & (frame_id < ends)
        first = hits.argmax()
        return slots[first][0] if hits[first] else None

    def _exact_slot(self, vp_hash, first_frame_id, gop_len):
        for slot, first, length in self._video_slots(vp_hash):
            if first == first_frame_id and length == gop_len:
                return slot
        return None

    def _video_slots(self, vp_hash):
        # Always called under flock. An unrelated insertion need not invalidate this video.
        key = int(vp_hash)
        version = None if self._versions is None else int(self._versions[key & self._bucket_mask])
        cached = self._by_video.get(key)
        if version is not None and cached is not None and cached[0] == version:
            return cached[1]
        rows = self._entries
        hits = np.flatnonzero((rows["state"] == _STATE_USED) & (rows["video_path_hash"] == vp_hash))
        slots = list(
            zip(hits.tolist(), rows["first_frame_id"][hits].tolist(), rows["gop_len"][hits].tolist())
        )
        if version is not None:
            if len(self._by_video) >= 4096 and key not in self._by_video:
                self._by_video.clear()
            self._by_video[key] = (version, slots, None)
        return slots

    def _invalidate_index(self, key, old):
        if self._versions is None:
            return None
        bucket = key & self._bucket_mask
        if old is not None and (old & self._bucket_mask) != bucket:
            other = old & self._bucket_mask
            self._versions[other] = int(self._versions[other]) + 1
        previous = int(self._versions[bucket])
        self._versions[bucket] = previous + 1
        return previous

    def _publish_index(self, slot, key, first, length, previous):
        if previous is None:
            return
        cached = self._by_video.get(key)
        if cached is not None and cached[0] == previous:
            # Preserve the original lowest-slot precedence for overlapping GOP ranges.
            slots = cached[1]
            pos = bisect_left(slots, (slot,))
            interval = (slot, first, length)
            if pos < len(slots) and slots[pos][0] == slot:
                slots[pos] = interval
            else:
                slots.insert(pos, interval)
            self._by_video[key] = (previous + 1, slots, None)

    # ------------------------------------------------------------------ #
    #  Main Process API
    # ------------------------------------------------------------------ #

    def read(self, ref: GopRef) -> np.ndarray:
        """Open a single zero-copy uint8 view and release its hand-off pin."""
        return self.get_batch([ref])[0]

    def _open_view(self, ref: GopRef) -> np.ndarray:
        # The ndarray owns the mmap. Unlinking a retired name cannot invalidate
        # an exported view, and the last view frees its mapping without a handle cache.
        name = str(ref.shm_name)
        if not name.startswith(f"{_SHM_PREFIX}_{self.store_id}_") or '/' in name:
            raise ValueError("SharedGopStore: invalid payload name")
        fd = os.open(f"/dev/shm/{name}", os.O_RDWR | os.O_NOFOLLOW)
        try:
            # Open the name on every call so an old, unlinked handle still fails.
            key = (name, ref.data_size)
            view = self._views.get(key)
            if view is None:
                mapping = mmap.mmap(fd, ref.data_size, access=mmap.ACCESS_WRITE)
                view = np.frombuffer(mapping, dtype=np.uint8)
                self._views[key] = view
            return view
        finally:
            os.close(fd)

    def get_batch(self, refs: Sequence[GopRef]) -> List[np.ndarray]:
        """Return one zero-copy view per input reference, in order.

        Pass the batch as received. Repeated GOPs share the same mapping.
        If any open fails, no hand-off pins are released and the batch can be retried.
        """
        refs = tuple(refs)
        with self._locked():
            unique, arrays = {}, []
            for ref in refs:
                key = (str(ref.shm_name), ref.data_size)
                if key not in unique:
                    unique[key] = self._open_view(ref)
                arrays.append(unique[key].view())
            self._unlink_orphans()
            # Reusing one reference for several views consumes one pin. Separate
            # worker lookups for the same GOP have equal fields but own one pin each.
            names = (ref.shm_name for ref in refs)
            pending = {
                id(name): name for name in names if isinstance(name, _PinnedName) and name._owns_pending_pin()
            }
            counts = Counter((name._location[2], str(name)) for name in pending.values())
            pins = self._entries['pins']
            for (slot, name), count in counts.items():
                if (
                    slot >= self.capacity
                    or self._entries['shm_name'][slot] != name.encode()
                    or pins[slot] < count
                ):
                    raise ValueError(f"Unbalanced GOP acknowledgement: {name}")
            for (slot, _), count in counts.items():
                pins[slot] -= count
            for name in pending.values():
                name._state = "opened"
                name._issuer = None
            return arrays

    def _adjust_pin(self, name: _PinnedName, slot: int, change: int) -> bool:
        """Account for a discarded reference or another delivery of an issued one."""
        with self._locked():
            # A concurrent local read may have opened the ref before the feeder acquired the lock.
            if change > 0 and name._state == "opened":
                return False
            entry = self._entries[slot]
            if entry['state'] != _STATE_USED or entry['shm_name'] != name.encode():
                if change > 0:
                    raise FileNotFoundError(name)
                return False
            pins = int(entry['pins']) + change
            if not 0 <= pins <= _MAX_PINS:
                raise OverflowError(f"Invalid SharedGopStore pin count for {name}: {pins}")
            entry['pins'] = pins
            return True

    # ------------------------------------------------------------------ #
    #  Stats
    # ------------------------------------------------------------------ #

    def get_stats(self) -> dict:
        """Per-process cache statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        used_slots = int(np.count_nonzero(self._entries['state'] == _STATE_USED))
        return {
            'hits': self._hits,
            'misses': self._misses,
            'hit_rate': hit_rate,
            'puts': self._puts,
            'evictions': self._evictions,
            'pool_usage': f"{used_slots}/{self.capacity}",
        }

    def reset_stats(self) -> None:
        """Reset per-process statistics counters."""
        self._hits = 0
        self._misses = 0
        self._puts = 0
        self._evictions = 0

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    def _find_free_or_evict(self) -> int:
        """Find a free slot or evict the least recently used unpinned entry under flock."""
        rows = self._entries
        free = np.flatnonzero(rows['state'] == _STATE_FREE)
        if free.size:
            return int(free[0])
        candidates = np.flatnonzero(rows['pins'] == 0)
        if not candidates.size:
            raise BufferError(f"SharedGopStore: all slots are pinned (capacity={self.capacity})")
        return int(candidates[rows['access_tick'][candidates].argmin()])

    def _unlink_orphans(self):
        """Unlink journaled names and clear their records under the store lock."""
        size = os.fstat(self._lock_fd).st_size
        if not size:
            return
        offset, tail = 0, b''
        while offset < size:
            chunk = os.pread(self._lock_fd, min(65536, size - offset), offset)
            if not chunk:
                raise OSError("SharedGopStore: incomplete retirement journal")
            offset += len(chunk)
            names = (tail + chunk).split(b'\n')
            tail = names.pop()
            for name in names:
                if not name.startswith(f"{_SHM_PREFIX}_{self.store_id}_".encode()) or b'/' in name:
                    raise ValueError("SharedGopStore: invalid retired name")
                try:
                    os.unlink(b'/dev/shm/' + name)
                except FileNotFoundError:
                    pass
        if tail:
            raise OSError("SharedGopStore: truncated retirement journal")
        os.ftruncate(self._lock_fd, 0)

    # ------------------------------------------------------------------ #
    #  Lifecycle
    # ------------------------------------------------------------------ #

    def discard_pending(self) -> None:
        """Cancel all outstanding references after abandoning this store's queue.

        Call from the creator after stopping the producers and disposing of the
        queue and its iterator. This is a store-wide cancellation: every unread
        reference must belong to work the caller has abandoned. The cached GOP
        bytes and previously opened views remain available.
        """
        if not self._is_creator or self._pid != _PROCESS_PID or self._lock_fd is None:
            raise RuntimeError("Only the open store's creator can discard pending references")
        with self._locked():
            rows = self._entries
            for slot in np.flatnonzero((rows['state'] == _STATE_USED) & (rows['pins'] != 0)):
                entry = rows[slot]
                old = entry['shm_name'].decode()
                new = f"{_SHM_PREFIX}_{self.store_id}_{self._next_tick()}_{entry['first_frame_id']}"
                # Retire the old identity so a late destructor cannot unpin a new delivery.
                self._invalidate_index(int(entry['video_path_hash']), None)
                entry['state'] = _STATE_FREE
                try:
                    os.rename(f"/dev/shm/{old}", f"/dev/shm/{new}")
                except FileNotFoundError:
                    entry['pins'] = 0
                    continue
                except OSError:
                    entry['state'] = _STATE_USED
                    raise
                entry['shm_name'] = new.encode()
                entry['pins'] = 0
                entry['state'] = _STATE_USED

    def cleanup(self) -> None:
        """Unlink **all** SharedMemory blocks and the lock file.

        Call from the main process on shutdown, including after :meth:`close`.
        """
        if self._cleaned_up:
            return  # A new store may now own the same names.
        self.close()

        _purge_payloads(self.store_id, include_staging=self._is_creator)

        # Unlink meta and tick SharedMemory
        if self._is_creator:
            try:
                self._meta_shm.unlink()
            except FileNotFoundError:
                pass
            try:
                self._tick_shm.unlink()
            except FileNotFoundError:
                pass
            try:
                os.unlink(self._lock_path)
            except FileNotFoundError:
                pass
        self._cleaned_up = True

    def close(self) -> None:
        """Close SharedMemory handles **without** unlinking.

        Call from worker processes before exit.
        """
        if self._lock_fd is None:
            return
        # Wait for a queue feeder that is using these mappings. A fork-inherited
        # file description shares its parent's flock and must not unlock it.
        guard = self._locked() if self._pid == _PROCESS_PID else nullcontext()
        try:
            with guard:
                lock_fd = self._lock_fd
                self._lock_fd = None
                _force_close_shm(self._meta_shm)
                _force_close_shm(self._tick_shm)
        except _ClosedStoreError:
            return
        try:
            os.close(lock_fd)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Module-private helpers
# ---------------------------------------------------------------------------


def _purge_payloads(store_id, *, include_staging):
    prefixes = (f"{_SHM_PREFIX}_{store_id}_",)
    if include_staging:
        prefixes += (f"gsp_{store_id}_",)
    with os.scandir("/dev/shm") as directory:
        for entry in directory:
            if entry.name.startswith(prefixes):
                try:
                    os.unlink(entry.path)
                except FileNotFoundError:
                    pass


def _force_close_shm(shm) -> None:
    """Close a SharedMemory handle, suppressing BufferError from live numpy views.

    When ``np.frombuffer(shm.buf)`` creates a zero-copy view, the numpy
    array holds a reference to the underlying mmap.  ``shm.close()`` then
    raises ``BufferError: cannot close exported pointers exist``.

    We catch this, then clear the internal ``_mmap`` and ``_buf`` attributes
    so that ``SharedMemory.__del__`` (called later by GC) does not re-raise
    the same error.  The actual backing memory is freed by the OS when the
    last numpy view is garbage-collected.
    """
    try:
        shm.close()
    except BufferError:
        # Prevent __del__ from retrying and printing the same traceback.
        shm._buf = None
        shm._mmap = None
    except Exception:
        pass


def _cleanup_stale_shm(name: str) -> None:
    """Remove a SharedMemory block left over from a previous run."""
    try:
        stale = shared_memory.SharedMemory(name=name, create=False)
        stale.close()
        stale.unlink()
    except FileNotFoundError:
        pass
