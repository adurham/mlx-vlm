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
  MLX_VLM_SMALL_PROMPT_TOKENS   a background request with a prompt this short or shorter is a "short job": it goes ahead of long background
                                jobs and may use the slot kept for short jobs, never the slot kept for a user. Default 0 = off.
  MLX_VLM_PROTECT_SHORT         1: while a SHORT background job is decoding, a peer's prefill yields to it (K decode steps per chunk, capped
                                chunk) exactly as it does for a user's decode. Measured live: every memory extraction is sent ~0.3 s before the
                                user's own turn, a cold 38-51K prefill of 30-45 s, and it was decoding at 3.7 tok/s (needs ~40) so its 30 s client
                                gave up. Protecting it costs the user's prefill only the few seconds the short job decodes.
  MLX_VLM_PROTECT_SHORT_MAX_TOKENS  a short job is protected only until it has generated this many tokens (default 600). Memory extractions
                                finish in a median of 88 tokens (p99 777); a short-prompt job that writes 1,500 tokens is not an extraction and
                                must not slow a user's prefill. Measured: unbounded protection took a user's cold 37K turn from 46 s to 76 s.
  MLX_VLM_SHORT_RESERVE         N slots that LONG background jobs may not take (default 0). Without it two 70-300 s review jobs held every
                                background slot and 900-token memory extractions (30 s client) waited 76-131 s and fell back to cloud.
  MLX_VLM_CANCEL_ON_DISCONNECT  1: a non-streaming request whose client has gone away is dropped from the queue, or stopped mid-decode,
                                instead of running to the end for nobody (12 such requests generated 14K tokens in 40 minutes).
  X-MLX-Class header            the CLIENT says what a request is: interactive (a human waits), normal (a job with a deadline, e.g. memory
                                extraction, a delegated child) or background (nobody waits, e.g. a post-turn review). Without a header the old
                                rule applies (stream=True -> interactive, else background), so a stale or unlabelled client behaves as before.
  MLX_VLM_UNLABELED_CLASS       what an unlabelled request is: stream (default, the old rule) | normal | interactive | background
  MLX_VLM_BG_LABEL_STORE        1: a request the client LABELLED `background` stores prefix-cache snapshots (a review or a delegated child is a
                                loop: turn N+1 extends turn N, so without a snapshot every turn re-reads the whole prompt cold, 16 s vs 2.5 s
                                at 20K). `normal` and unlabelled background rows still store nothing (one-shot jobs would only evict sessions).
  MLX_VLM_BG_ENTRY_MAX          N: with MLX_VLM_BG_LABEL_STORE, entries stored for client-labelled background requests hold at most N of the shared
                                APC_CHECKPOINT_ENTRIES slots, and a background store may only evict another BACKGROUND entry (it is dropped instead when
                                none is left). A background entry is also the first victim of every other store and of memory pressure. 0 = no quota (stock LRU).
  MLX_VLM_ADMISSION_MAX_INFLIGHT  N: at N generation requests in the server (running + queued) a NEW request the client labelled normal or
                                background is refused at once with HTTP 503 + Retry-After (MLX_VLM_ADMISSION_RETRY_AFTER_S, default 3) and
                                an OpenAI-shaped body, so a client with a cloud fallback leaves instead of queueing behind full slots.
                                Interactive and unlabelled requests are always admitted. 0 = off (stock).
  MLX_VLM_EFFORT_ALIASES        1: map the reasoning_effort a client sends onto what the model's template accepts (none/false/0/disabled -> off,
                                minimal -> low, medium -> high, max/ultra -> xhigh). A value the model already accepts, or one we do not know, passes
                                through untouched, so a template that rejects it still says so. Off = stock (Qwen4 answers HTTP 500 to `none` and `medium`).
  MLX_VLM_APC_BG_STORE          1: background rows store prefix-cache snapshots like any other (default 0 once priority is on).
                                Background prompts were never reused (0 of 79), yet each stored up to 8 snapshots into an
                                8-entry LRU, evicting the interactive sessions' entries (459 stores vs 35 hits in 4 h).
  MLX_VLM_APC_CHECKPOINTS_PER_REQUEST  cap on snapshots one request may store (default 0 = stock: as many as APC_CHECKPOINT_ENTRIES)
"""
from __future__ import annotations

import contextvars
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


def protect_short() -> bool:
    return os.environ.get("MLX_VLM_PROTECT_SHORT", "").lower() in ("1", "true", "yes")


def protect_short_max_tokens() -> int:
    return max(1, _env_int("MLX_VLM_PROTECT_SHORT_MAX_TOKENS", 600))


def short_reserve() -> int:
    return max(0, _env_int("MLX_VLM_SHORT_RESERVE", 0))


def small_prompt_tokens() -> int:
    return max(0, _env_int("MLX_VLM_SMALL_PROMPT_TOKENS", 0))


def cancel_on_disconnect() -> bool:
    return os.environ.get("MLX_VLM_CANCEL_ON_DISCONNECT", "").lower() in ("1", "true", "yes")


class ClientDisconnected(Exception):
    """The HTTP client went away before the generation finished."""


class CancelToken:
    """Set when the HTTP client goes away. Hooks run once, on whichever thread sets it (or immediately if already set)."""

    def __init__(self):
        self._ev = threading.Event()
        self._hooks: list = []
        self._lock = threading.Lock()

    def is_set(self) -> bool:
        return self._ev.is_set()

    def set(self) -> None:
        with self._lock:
            already = self._ev.is_set()
            self._ev.set()
            hooks, self._hooks = self._hooks, []
        if already:
            return
        for fn in hooks:
            try:
                fn()
            except Exception:
                pass

    def on_cancel(self, fn) -> None:
        with self._lock:
            if not self._ev.is_set():
                self._hooks.append(fn)
                return
        try:
            fn()
        except Exception:
            pass


CLASS_HEADER = b"x-mlx-class"
VALID_CLASSES = ("interactive", "normal", "background")
REQUEST_CLASS: "contextvars.ContextVar[str]" = contextvars.ContextVar("mlx_vlm_request_class", default="")


_WARNED_CLASS_VALUES: set = set()


def class_from_header(value) -> str:
    """The class named by an X-MLX-Class header value, or "" when it is absent or not one of VALID_CLASSES.
    A present-but-unknown value is ignored (the request is treated as unlabelled) and logged once per distinct value."""
    v = (value or "").strip().lower() if isinstance(value, str) else ""
    if v in VALID_CLASSES:
        return v
    if v and v not in _WARNED_CLASS_VALUES and len(_WARNED_CLASS_VALUES) < 32:
        _WARNED_CLASS_VALUES.add(v)
        import logging
        logging.getLogger(__name__).warning("X-MLX-Class value %r is not one of %s; treating the request as unlabelled", v[:40], VALID_CLASSES)
    return ""


def unlabeled_class() -> str:
    v = os.environ.get("MLX_VLM_UNLABELED_CLASS", "stream").strip().lower()
    return v if v in ("stream",) + VALID_CLASSES else "stream"


def resolve_request_class(label: str, stream: bool):
    """(label, interactive): ``label`` is the explicit class ("" when the client sent none) and ``interactive`` drives admission,
    the reserved slot and decode protection. An explicit label always wins; otherwise MLX_VLM_UNLABELED_CLASS decides, and its
    default ``stream`` is the original rule: a streaming request is interactive."""
    if label in VALID_CLASSES:
        return label, label == "interactive"
    fallback = unlabeled_class()
    if fallback == "stream":
        return "", bool(stream)
    return fallback, fallback == "interactive"


def class_name(args) -> str:
    """The class to show in logs for a request's GenerationArguments, with where it came from:
    ``interactive`` / ``normal`` / ``background`` when the client labelled it, ``interactive*`` / ``background*`` when the stream
    rule decided (the star = fallback, no header). A run that is all stars means the header never arrives."""
    label = getattr(args, "request_class", "") or ""
    if label:
        return label
    return "interactive*" if getattr(args, "interactive", False) else "background*"


class RequestClassMiddleware:
    """Pure-ASGI: reads X-MLX-Class into REQUEST_CLASS for the lifetime of the request (the outermost middleware, so the
    BaseHTTPMiddleware layers below inherit it). Unknown values are ignored, never an error."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        label = ""
        for key, value in scope.get("headers") or ():
            if key == CLASS_HEADER:
                label = class_from_header(value.decode("latin-1"))
                break
        token = REQUEST_CLASS.set(label)
        try:
            return await self.app(scope, receive, send)
        finally:
            REQUEST_CLASS.reset(token)


def admission_max_inflight() -> int:
    """MLX_VLM_ADMISSION_MAX_INFLIGHT: the most generation requests the server accepts at once before it refuses NEW labelled
    non-interactive ones (0 = off, stock). It counts running AND queued requests, so with the slot count it means "no queue"."""
    return max(0, _env_int("MLX_VLM_ADMISSION_MAX_INFLIGHT", 0))


def admission_retry_after_s() -> int:
    return max(1, _env_int("MLX_VLM_ADMISSION_RETRY_AFTER_S", 3))


# Generation endpoints. Everything else (health, models, metrics, a canary's GET) is never counted and never refused.
_GENERATION_SUFFIXES = ("/chat/completions", "/completions", "/responses", "/messages")


class AdmissionGate:
    """Thread-safe count of generation requests in the server, with the refusal rule. Pure python, no mlx.

    Why: a node holds a few conversations (slots + a small prefix-cache quota). Past that, extra requests only queue, and measured on
    Studio 2 four delegated children behind three slots gave a 280 s queue wait and 46 s prefills (23% cache hits) where two gave 10 s
    and 1.7 s (95%). A client with a cloud fallback is better off told "full" at once than made to wait.

    Rule: a request is refused only when the cap is on, the count is at the cap, and the client LABELLED it normal or background. An
    interactive request (a person) and an unlabelled one (we cannot tell: the stream flag lives in the body) are always admitted; they
    still count, so they push background work out rather than the other way round."""

    def __init__(self):
        self._lock = threading.Lock()
        self.in_flight = 0
        self.refused = 0

    def try_enter(self, label: str, cap: int) -> bool:
        with self._lock:
            if cap > 0 and label in ("normal", "background") and self.in_flight >= cap:
                self.refused += 1
                return False
            self.in_flight += 1
            return True

    def leave(self) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)


ADMISSION = AdmissionGate()


def is_generation_request(scope) -> bool:
    return scope.get("method") == "POST" and str(scope.get("path") or "").rstrip("/").endswith(_GENERATION_SUFFIXES)


class AdmissionMiddleware:
    """Pure-ASGI, installed inside RequestClassMiddleware so REQUEST_CLASS is already set. Refuses with HTTP 503 + Retry-After and an
    OpenAI-shaped error body: Hermes treats 503 as "overloaded", honours Retry-After, retries a couple of times (the slot may free) and
    then walks the role's fallback chain (cloud). The cap is read per request so a restart is the only way to change it."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        cap = admission_max_inflight()
        if cap <= 0 or scope.get("type") != "http" or not is_generation_request(scope):
            return await self.app(scope, receive, send)
        label = REQUEST_CLASS.get()
        if not ADMISSION.try_enter(label, cap):
            import json
            import logging

            logging.getLogger(__name__).warning(
                "Admission refused: class=%s in_flight=%d cap=%d refused_total=%d", label, ADMISSION.in_flight, cap, ADMISSION.refused
            )
            body = json.dumps({"error": {"message": f"lane at capacity ({ADMISSION.in_flight} requests in flight, cap {cap}); retry shortly or use another provider",
                                         "type": "server_overloaded", "code": "at_capacity"}}).encode()
            await send({"type": "http.response.start", "status": 503, "headers": [
                (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                (b"retry-after", str(admission_retry_after_s()).encode())]})
            await send({"type": "http.response.body", "body": body})
            return None
        try:
            return await self.app(scope, receive, send)
        finally:
            ADMISSION.leave()


def bg_entry_max() -> int:
    return max(0, _env_int("MLX_VLM_BG_ENTRY_MAX", 0))


def plan_exact_store(order, new_bg: bool, total_max: int, bg_max: int):
    """Which exact-cache entries to evict so one new entry fits. ``order`` = [(key, is_background), ...] oldest first, WITHOUT the new
    entry. Returns (keys_to_evict, allowed). bg_max == 0 is the stock rule (evict the oldest until it fits). With bg_max > 0: a background
    entry is capped at bg_max entries, never evicts a non-background one (the store is refused instead), and every other store evicts
    background entries before anyone else's."""
    evict = []
    if bg_max > 0 and new_bg:
        bgs = [k for k, b in order if b]
        while len(bgs) >= bg_max:
            evict.append(bgs.pop(0))
    remaining = [(k, b) for k, b in order if k not in evict]
    over = len(remaining) + 1 - total_max
    if over <= 0:
        return evict, True
    if bg_max > 0 and new_bg:
        bgs = [k for k, b in remaining if b]
        if len(bgs) < over:
            return [], False                       # it would have to evict a person's entry: drop the background store instead
        return evict + bgs[:over], True
    if bg_max > 0:
        ranked = [k for k, b in remaining if b] + [k for k, b in remaining if not b]
    else:
        ranked = [k for k, _ in remaining]
    return evict + ranked[:over], True


def pressure_victim(order, bg_max: int):
    """Key to drop first when memory is short: the oldest background entry when a quota is configured, else the oldest entry."""
    if not order:
        return None
    if bg_max > 0:
        for k, b in order:
            if b:
                return k
    return order[0][0]


EFFORT_ALIASES = {
    "none": "off", "false": "off", "0": "off", "disabled": "off", "disable": "off",
    "minimal": "low", "min": "low",
    "medium": "high", "med": "high", "normal": "high",
    "max": "xhigh", "maximum": "xhigh", "ultra": "xhigh",
}


def effort_aliases_enabled() -> bool:
    return os.environ.get("MLX_VLM_EFFORT_ALIASES", "").lower() in ("1", "true", "yes")


def alias_reasoning_effort(effort):
    """The effort to hand the chat template: an alias is mapped, anything else is returned unchanged (lower-cased form is NOT forced on
    unknown values, so a typo still reaches the template and is rejected there). Always a no-op unless MLX_VLM_EFFORT_ALIASES is on."""
    if effort is None or not effort_aliases_enabled():
        return effort
    key = str(effort).strip().lower()
    return EFFORT_ALIASES.get(key, effort)


def bg_label_store() -> bool:
    return os.environ.get("MLX_VLM_BG_LABEL_STORE", "").lower() in ("1", "true", "yes")


def is_bg_entry(args) -> bool:
    """True when a request's stored snapshots count against the background quota: it stores only because the client labelled it background."""
    return (not apc_bg_store()) and bg_label_store() and (getattr(args, "request_class", "") or "") == "background"


def stores_snapshots(args) -> bool:
    """Whether a non-interactive request should leave prefix-cache snapshots behind."""
    if apc_bg_store():
        return True
    return bg_label_store() and (getattr(args, "request_class", "") or "") == "background"


def apc_bg_store() -> bool:
    return os.environ.get("MLX_VLM_APC_BG_STORE", "").lower() in ("1", "true", "yes")


def apc_checkpoints_per_request() -> int:
    return max(0, _env_int("MLX_VLM_APC_CHECKPOINTS_PER_REQUEST", 0))


def is_interactive(request) -> bool:
    return bool(getattr(getattr(request, "args", None), "interactive", False))


def is_short_job(request, limit: Optional[int] = None) -> bool:
    """A background request small enough to finish in seconds (see MLX_VLM_SMALL_PROMPT_TOKENS)."""
    label = getattr(getattr(request, "args", None), "request_class", "") or ""
    if label == "normal":
        return True            # an explicit label is deliberate: a job with a deadline gets the short lane whatever its size
    if label in ("background", "interactive"):
        return False
    limit = small_prompt_tokens() if limit is None else limit
    if limit <= 0 or is_interactive(request):
        return False
    n = getattr(request, "prompt_tokens", None)
    return isinstance(n, int) and n <= limit


def is_cancelled(request) -> bool:
    tok = getattr(getattr(request, "args", None), "cancel_token", None)
    return bool(tok is not None and tok.is_set())


class PriorityRequestQueue:
    """Drop-in for ``queue.Queue`` holding QueuedGenerationRequest items plus the ``None`` stop sentinel.

    Three ranks: interactive (a user's streaming session), short background jobs, long background jobs. Pop order: stop sentinel,
    then a background request that has waited longer than ``max_bg_wait_s`` (aging, so interactive work cannot starve background
    forever), then interactive FIFO, then short jobs, then long jobs. ``max_rank`` limits what may be popped: 0 = interactive only (how the
    server keeps a slot free for a user), 1 = also short jobs (how it keeps a slot free for them), 2 = everything. Short jobs are not
    allowed into the user's slot: measured, they held it ~26 s each behind long prefills and a user's wait went from 0.8 s to 40 s.
    With ``enabled=False`` everything is one FIFO, i.e. stock behaviour.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_bg_wait_s: Optional[float] = None,
        clock: Callable[[], float] = time.perf_counter,
        classify: Callable[[object], bool] = is_interactive,
        is_short: Optional[Callable[[object], bool]] = None,
    ):
        self._enabled = enabled
        self._max_bg_wait_s = bg_max_wait_s() if max_bg_wait_s is None else max_bg_wait_s
        self._clock = clock
        self._classify = classify
        self._is_short = is_short if is_short is not None else is_short_job
        self._cv = threading.Condition()
        self._stop = 0
        self._interactive: deque = deque()
        self._short: deque = deque()
        self._background: deque = deque()

    # -- helpers -------------------------------------------------------------------------------------------------
    def _stamp(self, item) -> float:
        t = getattr(item, "queued_at", None)
        return float(t) if isinstance(t, (int, float)) else self._clock()

    def _qsize(self) -> int:
        return self._stop + len(self._interactive) + len(self._short) + len(self._background)

    def _lane(self, item) -> deque:
        if not self._enabled or self._classify(item):
            return self._interactive
        return self._short if self._is_short(item) else self._background

    def _pop(self, max_rank: int = 2):
        if self._stop:
            self._stop -= 1
            return None
        if self._enabled and max_rank >= 1 and self._max_bg_wait_s > 0:
            heads = [d for d, r in ((self._short, 1), (self._background, 2)) if d and max_rank >= r]
            if heads:
                oldest = min(heads, key=lambda d: d[0][0])
                if self._clock() - oldest[0][0] > self._max_bg_wait_s:
                    return oldest.popleft()[1]
        if self._interactive:
            return self._interactive.popleft()[1]
        if max_rank >= 1 and self._short:
            return self._short.popleft()[1]
        if max_rank >= 2 and self._background:
            return self._background.popleft()[1]
        raise Empty

    # -- queue.Queue surface -------------------------------------------------------------------------------------
    def put(self, item) -> None:
        with self._cv:
            if item is None:
                self._stop += 1
            else:
                self._lane(item).append((self._stamp(item), item))
            self._cv.notify()

    def unget(self, item) -> None:
        """Put an already-popped item back at the front of its lane (keeps its original queue time)."""
        with self._cv:
            self._lane(item).appendleft((self._stamp(item), item))
            self._cv.notify()

    def get_nowait(self, max_rank: int = 2):
        with self._cv:
            return self._pop(max_rank)

    def get(self, block: bool = True, timeout: Optional[float] = None, max_rank: int = 2):
        with self._cv:
            if not block:
                return self._pop(max_rank)
            end = None if timeout is None else self._clock() + timeout
            while True:
                try:
                    return self._pop(max_rank)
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
            return len(self._interactive), len(self._short), len(self._background)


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
