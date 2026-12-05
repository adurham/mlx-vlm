"""Interactive-first request priority for the continuous-batching server (adurham fork).

Why: one GPU worker serves a few concurrent rows. A user's streaming session (``stream=True``, "interactive") was observed
waiting 60-150 s for a slot while every slot was held by non-streaming background jobs (memory extraction, review, search),
and two cold prefills admitted together split the chunk budget so neither finished early.

Nothing here imports mlx, so it is unit-testable anywhere. Everything is OFF unless MLX_VLM_PRIORITY_QUEUE=1 (or a
reserve is configured), and with the env unset behaviour is the stock FIFO.

  MLX_VLM_PRIORITY_QUEUE        1/true: interactive rows are admitted before background ones, one class per prefill batch
  MLX_VLM_INTERACTIVE_RESERVE   N slots that background rows may not take (default 0; clamped to max_num_seqs-1)
  MLX_VLM_BG_MAX_WAIT_S         a background request waiting longer than this is admitted ahead of interactive (default 120; 0 = never)
  MLX_VLM_PREFILL_SOLO_MIN      prompts at least this long are prefilled alone so a peer cannot halve their chunk budget (default 4096)
  MLX_VLM_BG_DECODE_PER_PREFILL decode steps per prefill chunk while NO interactive row is decoding (default 4)
  MLX_VLM_APC_BG_STORE          1: background rows store prefix-cache snapshots like any other (default 0 once priority is on).
                                Background prompts were never reused (0 of 79), yet each stored up to 8 snapshots into an
                                8-entry LRU, evicting the interactive sessions' entries (459 stores vs 35 hits in 4 h).
  MLX_VLM_APC_CHECKPOINTS_PER_REQUEST  cap on snapshots one request may store (default 0 = stock: as many as APC_CHECKPOINT_ENTRIES)
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from queue import Empty
from typing import Callable, Optional


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def interactive_reserve() -> int:
    return max(0, _env_int("MLX_VLM_INTERACTIVE_RESERVE", 0))


def priority_enabled() -> bool:
    return os.environ.get("MLX_VLM_PRIORITY_QUEUE", "").lower() in ("1", "true", "yes") or interactive_reserve() > 0


def bg_max_wait_s() -> float:
    return _env_float("MLX_VLM_BG_MAX_WAIT_S", 120.0)


def prefill_solo_min() -> int:
    return max(0, _env_int("MLX_VLM_PREFILL_SOLO_MIN", 4096))


def bg_decode_per_prefill() -> int:
    return max(1, _env_int("MLX_VLM_BG_DECODE_PER_PREFILL", 4))


def apc_bg_store() -> bool:
    return os.environ.get("MLX_VLM_APC_BG_STORE", "").lower() in ("1", "true", "yes")


def apc_checkpoints_per_request() -> int:
    return max(0, _env_int("MLX_VLM_APC_CHECKPOINTS_PER_REQUEST", 0))


def is_interactive(request) -> bool:
    return bool(getattr(getattr(request, "args", None), "interactive", False))


class PriorityRequestQueue:
    """Drop-in for ``queue.Queue`` holding QueuedGenerationRequest items plus the ``None`` stop sentinel.

    Pop order: stop sentinel, then a background request that has waited longer than ``max_bg_wait_s`` (aging, so a flood of
    interactive work cannot starve background forever), then interactive FIFO, then background FIFO.  ``unget`` returns an
    item to the FRONT of its class, so an item that was popped but could not be admitted keeps its place.
    With ``enabled=False`` everything is one FIFO, i.e. stock behaviour.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_bg_wait_s: Optional[float] = None,
        clock: Callable[[], float] = time.perf_counter,
        classify: Callable[[object], bool] = is_interactive,
    ):
        self._enabled = enabled
        self._max_bg_wait_s = bg_max_wait_s() if max_bg_wait_s is None else max_bg_wait_s
        self._clock = clock
        self._classify = classify
        self._cv = threading.Condition()
        self._stop = 0
        self._interactive: deque = deque()
        self._background: deque = deque()

    # -- helpers -------------------------------------------------------------------------------------------------
    def _stamp(self, item) -> float:
        t = getattr(item, "queued_at", None)
        return float(t) if isinstance(t, (int, float)) else self._clock()

    def _qsize(self) -> int:
        return self._stop + len(self._interactive) + len(self._background)

    def _pop(self):
        if self._stop:
            self._stop -= 1
            return None
        if self._background and self._enabled and self._max_bg_wait_s > 0:
            if self._clock() - self._background[0][0] > self._max_bg_wait_s:
                return self._background.popleft()[1]
        if self._interactive:
            return self._interactive.popleft()[1]
        if self._background:
            return self._background.popleft()[1]
        raise Empty

    # -- queue.Queue surface -------------------------------------------------------------------------------------
    def put(self, item) -> None:
        with self._cv:
            if item is None:
                self._stop += 1
            elif self._enabled and not self._classify(item):
                self._background.append((self._stamp(item), item))
            else:
                self._interactive.append((self._stamp(item), item))
            self._cv.notify()

    def unget(self, item) -> None:
        """Put an already-popped item back at the front of its class (keeps its original queue time)."""
        with self._cv:
            entry = (self._stamp(item), item)
            if self._enabled and not self._classify(item):
                self._background.appendleft(entry)
            else:
                self._interactive.appendleft(entry)
            self._cv.notify()

    def get_nowait(self):
        with self._cv:
            return self._pop()

    def get(self, block: bool = True, timeout: Optional[float] = None):
        with self._cv:
            if not block:
                return self._pop()
            end = None if timeout is None else self._clock() + timeout
            while True:
                try:
                    return self._pop()
                except Empty:
                    if end is None:
                        self._cv.wait()
                        continue
                    remaining = end - self._clock()
                    if remaining <= 0:
                        raise
                    self._cv.wait(remaining)

    def empty(self) -> bool:
        with self._cv:
            return self._qsize() == 0

    def qsize(self) -> int:
        with self._cv:
            return self._qsize()

    def counts(self) -> tuple:
        with self._cv:
            return len(self._interactive), len(self._background)


def plan_prefill_window(sequences, interactive_uids, *, max_rows: int, solo_min: int):
    """Order the engine's waiting prompts and choose which ones to prefill together.

    ``sequences`` is the engine's list of (uid, prompt_ids, ...) tuples, FIFO. Returns ``(ordered, n)``: ``ordered`` has
    interactive rows first (stable within a class) and ``ordered[:n]`` is the prefill batch. A batch never mixes classes.
    A background row is always prefilled alone, and so is any prompt of ``solo_min`` tokens or more, because rows in one
    prompt batch share the chunk budget equally: batching adds no throughput and only delays whichever finishes first.
    """
    if not sequences:
        return sequences, 0
    ordered = sorted(sequences, key=lambda s: 0 if s[0] in interactive_uids else 1)  # sorted() is stable
    first_interactive = ordered[0][0] in interactive_uids
    if not first_interactive:
        return ordered, 1
    n = 0
    for s in ordered[:max_rows]:
        if s[0] not in interactive_uids:
            break
        long_prompt = solo_min > 0 and len(s[1]) >= solo_min
        if long_prompt and n > 0:
            break
        n += 1
        if long_prompt:
            break
    return ordered, max(1, n)
