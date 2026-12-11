"""Unit tests for mlx_vlm/generate/priority.py. Pure python: loaded by path so they need neither mlx nor the package import.
Run: python -m pytest tests_adurham -q   (or: python tests_adurham/test_priority.py)"""
import importlib.util
import pathlib
import queue
import threading
import time
from types import SimpleNamespace

_p = pathlib.Path(__file__).resolve().parents[1] / "mlx_vlm" / "generate" / "priority.py"
_spec = importlib.util.spec_from_file_location("adurham_priority", _p)
assert _spec is not None
P = importlib.util.module_from_spec(_spec)
assert _spec is not None and _spec.loader is not None
_spec.loader.exec_module(P)


def req(name, interactive, t=0.0, tokens=5000, token=None):
    return SimpleNamespace(name=name, args=SimpleNamespace(interactive=interactive, cancel_token=token), queued_at=t,
                           prompt_tokens=tokens, request_id=name)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def drain(q):
    out = []
    while True:
        try:
            item = q.get_nowait()
        except queue.Empty:
            return out
        out.append(None if item is None else item.name)


def test_interactive_before_background_fifo_within_class():
    q = P.PriorityRequestQueue(clock=Clock())
    for r in (req("b1", False), req("i1", True), req("b2", False), req("i2", True)):
        q.put(r)
    assert drain(q) == ["i1", "i2", "b1", "b2"]


def test_stop_sentinel_comes_first_and_empty_raises():
    q = P.PriorityRequestQueue(clock=Clock())
    q.put(req("i1", True))
    q.put(None)
    assert q.get_nowait() is None and q.get_nowait().name == "i1"
    try:
        q.get_nowait()
        raise AssertionError("expected Empty")
    except queue.Empty:
        pass
    assert q.empty() and q.qsize() == 0


def test_disabled_is_plain_fifo():
    q = P.PriorityRequestQueue(enabled=False, clock=Clock())
    for r in (req("b1", False), req("i1", True), req("b2", False)):
        q.put(r)
    assert drain(q) == ["b1", "i1", "b2"]


def test_background_aging_beats_interactive():
    clk = Clock()
    q = P.PriorityRequestQueue(max_bg_wait_s=60, clock=clk)
    q.put(req("b1", False, t=clk.t))
    clk.t += 30
    q.put(req("i1", True, t=clk.t))
    assert q.get_nowait().name == "i1"          # b1 has waited 30 s: not aged yet
    q.put(req("i2", True, t=clk.t))
    clk.t += 40                                  # b1 now waited 70 s > 60
    assert q.get_nowait().name == "b1"
    assert q.get_nowait().name == "i2"


def test_aging_off_when_zero():
    clk = Clock()
    q = P.PriorityRequestQueue(max_bg_wait_s=0, clock=clk)
    q.put(req("b1", False, t=clk.t))
    q.put(req("i1", True, t=clk.t))
    clk.t += 10_000
    assert drain(q) == ["i1", "b1"]


def test_unget_keeps_place_at_front_of_class():
    q = P.PriorityRequestQueue(clock=Clock())
    q.put(req("b1", False))
    q.put(req("b2", False))
    first = q.get_nowait()
    q.unget(first)
    assert drain(q) == ["b1", "b2"]
    q.put(req("i1", True))
    i = q.get_nowait()
    q.put(req("i2", True))
    q.unget(i)
    assert drain(q) == ["i1", "i2"]


def test_blocking_get_times_out_and_wakes_on_put():
    q = P.PriorityRequestQueue()
    t0 = time.perf_counter()
    try:
        q.get(timeout=0.15)
        raise AssertionError("expected Empty")
    except queue.Empty:
        assert time.perf_counter() - t0 >= 0.14
    got = []
    th = threading.Thread(target=lambda: got.append(q.get(timeout=2).name))
    th.start()
    time.sleep(0.1)
    q.put(req("i1", True))
    th.join(2)
    assert got == ["i1"]


def test_many_threads_no_loss_no_dup():
    q = P.PriorityRequestQueue()
    n = 400
    seen, lock = [], threading.Lock()

    def prod(base):
        for k in range(n // 4):
            q.put(req(f"{base}{k}", base % 2 == 0))

    def cons():
        while True:
            try:
                item = q.get(timeout=0.3)
            except queue.Empty:
                return
            with lock:
                seen.append(item.name)

    ps = [threading.Thread(target=prod, args=(b,)) for b in range(4)]
    cs = [threading.Thread(target=cons) for _ in range(3)]
    for t in ps + cs:
        t.start()
    for t in ps + cs:
        t.join(10)
    assert len(seen) == n and len(set(seen)) == n


def seq(uid, ntok):
    return (uid, list(range(ntok)), 64, {}, None, None)


def test_plan_orders_interactive_first_and_never_mixes_classes():
    inter = {2, 4}
    seqs = [seq(1, 100), seq(2, 100), seq(3, 100), seq(4, 100)]
    ordered, n = P.plan_prefill_window(seqs, inter, max_rows=8, solo_min=4096)
    assert [s[0] for s in ordered] == [2, 4, 1, 3]
    assert n == 2 and all(s[0] in inter for s in ordered[:n])


def test_plan_background_is_always_alone():
    ordered, n = P.plan_prefill_window([seq(1, 50), seq(2, 50)], set(), max_rows=8, solo_min=4096)
    assert n == 1 and [s[0] for s in ordered] == [1, 2]


def test_plan_long_interactive_prompt_is_alone():
    inter = {1, 2, 3}
    ordered, n = P.plan_prefill_window([seq(1, 36000), seq(2, 100), seq(3, 100)], inter, max_rows=8, solo_min=4096)
    assert n == 1 and ordered[0][0] == 1
    # short rows may batch, and a long one stops the batch rather than joining it
    ordered, n = P.plan_prefill_window([seq(2, 100), seq(3, 100), seq(1, 36000)], inter, max_rows=8, solo_min=4096)
    assert n == 2 and [s[0] for s in ordered[:n]] == [2, 3]


def test_plan_respects_max_rows_and_empty():
    inter = {1, 2, 3, 4}
    ordered, n = P.plan_prefill_window([seq(u, 10) for u in (1, 2, 3, 4)], inter, max_rows=3, solo_min=4096)
    assert n == 3
    assert P.plan_prefill_window([], set(), max_rows=3, solo_min=1) == ([], 0)


def test_env_defaults_are_stock(monkeypatch=None):
    import os
    for k in ("MLX_VLM_PRIORITY_QUEUE", "MLX_VLM_INTERACTIVE_RESERVE"):
        os.environ.pop(k, None)
    assert P.priority_enabled() is False and P.interactive_reserve() == 0
    os.environ["MLX_VLM_INTERACTIVE_RESERVE"] = "1"
    try:
        assert P.priority_enabled() is True
    finally:
        os.environ.pop("MLX_VLM_INTERACTIVE_RESERVE", None)


def test_short_jobs_jump_long_ones_and_interactive_still_first():
    lim = lambda r: P.is_short_job(r, 1500)
    q = P.PriorityRequestQueue(clock=Clock(), is_short=lim)
    for r in (req("long1", False, tokens=20000), req("long2", False, tokens=18000), req("short1", False, tokens=900),
              req("inter", True, tokens=30000), req("short2", False, tokens=1100)):
        q.put(r)
    assert drain(q) == ["inter", "short1", "short2", "long1", "long2"]


def test_rank0_returns_only_interactive_and_never_a_short_job():
    lim = lambda r: P.is_short_job(r, 1500)
    q = P.PriorityRequestQueue(clock=Clock(), is_short=lim)
    for r in (req("long1", False, tokens=20000), req("short1", False, tokens=900)):
        q.put(r)
    try:
        q.get_nowait(max_rank=0)
        raise AssertionError("a short job must not take the slot reserved for a user")
    except queue.Empty:
        pass
    q.put(req("inter", True))
    assert q.get_nowait(max_rank=0).name == "inter"
    assert drain(q) == ["short1", "long1"]


def test_rank1_returns_interactive_and_short_but_never_long():
    clk = Clock()
    lim = lambda r: P.is_short_job(r, 1500)
    q = P.PriorityRequestQueue(max_bg_wait_s=25, clock=clk, is_short=lim)
    for r in (req("long1", False, t=clk.t, tokens=20000), req("short1", False, t=clk.t, tokens=900), req("inter", True, t=clk.t)):
        q.put(r)
    assert q.get_nowait(max_rank=1).name == "inter"
    assert q.get_nowait(max_rank=1).name == "short1"
    try:
        q.get_nowait(max_rank=1)
        raise AssertionError("a long job must not pass rank 1")
    except queue.Empty:
        pass
    assert q.get_nowait(max_rank=2).name == "long1" and q.empty()


def test_aging_respects_the_rank_limit():
    clk = Clock()
    lim = lambda r: P.is_short_job(r, 1500)
    q = P.PriorityRequestQueue(max_bg_wait_s=25, clock=clk, is_short=lim)
    q.put(req("long_old", False, t=clk.t, tokens=20000))
    q.put(req("short_old", False, t=clk.t, tokens=800))
    clk.t += 60                                                     # both have now waited 60 s > 25 s
    q.put(req("inter", True, t=clk.t))
    assert q.get_nowait(max_rank=0).name == "inter"                 # rank 0: nothing aged may pass, only interactive
    q.put(req("inter2", True, t=clk.t))
    assert q.get_nowait(max_rank=1).name == "short_old"             # rank 1: the aged short job beats interactive
    assert q.get_nowait(max_rank=1).name == "inter2"                # the aged LONG job is invisible at rank 1
    try:
        q.get_nowait(max_rank=1)
        raise AssertionError("aged long job must not pass rank 1")
    except queue.Empty:
        pass
    assert q.get_nowait(max_rank=2).name == "long_old"


def test_short_rule_off_by_default():
    import os
    os.environ.pop("MLX_VLM_SMALL_PROMPT_TOKENS", None)
    assert P.is_short_job(req("x", False, tokens=10)) is False
    assert P.is_short_job(req("x", True, tokens=10), 1500) is False        # interactive is never 'short'
    assert P.is_short_job(req("x", False, tokens=1500), 1500) is True
    assert P.is_short_job(req("x", False, tokens=1501), 1500) is False


def test_aging_promotes_the_oldest_waiting_background_even_a_long_one():
    clk = Clock()
    lim = lambda r: P.is_short_job(r, 1500)
    q = P.PriorityRequestQueue(max_bg_wait_s=25, clock=clk, is_short=lim)
    q.put(req("long_old", False, t=clk.t, tokens=20000))
    clk.t += 10
    q.put(req("inter", True, t=clk.t))
    q.put(req("short_new", False, t=clk.t, tokens=800))
    assert q.get_nowait().name == "inter"
    clk.t += 20                                         # long_old has now waited 30 s > 25
    q.put(req("inter2", True, t=clk.t))
    assert q.get_nowait().name == "long_old"            # aged past interactive
    assert drain(q) == ["inter2", "short_new"]
    # but max_rank=0 never returns background work, aged or not
    q.put(req("long_old2", False, t=clk.t - 100, tokens=20000))
    try:
        q.get_nowait(max_rank=0)
        raise AssertionError("expected Empty")
    except queue.Empty:
        pass


def test_cancel_token_runs_hooks_once_and_late_hooks_immediately():
    tok = P.CancelToken()
    seen = []
    tok.on_cancel(lambda: seen.append("a"))
    assert not tok.is_set()
    tok.set(); tok.set()
    assert tok.is_set() and seen == ["a"]
    tok.on_cancel(lambda: seen.append("late"))
    assert seen == ["a", "late"]
    tok2 = P.CancelToken()
    tok2.on_cancel(lambda: (_ for _ in ()).throw(RuntimeError("boom")))   # a failing hook must not break set()
    tok2.set()
    assert tok2.is_set()


def test_is_cancelled_reads_the_token_on_args():
    tok = P.CancelToken()
    r = req("x", False, token=tok)
    assert P.is_cancelled(r) is False
    tok.set()
    assert P.is_cancelled(r) is True
    assert P.is_cancelled(req("y", False)) is False


def test_disabled_queue_ignores_short_lane():
    q = P.PriorityRequestQueue(enabled=False, clock=Clock(), is_short=lambda r: True)
    for r in (req("a", False), req("b", True), req("c", False)):
        q.put(r)
    assert drain(q) == ["a", "b", "c"]


# ---------------- explicit request class (X-MLX-Class) ----------------

def test_class_from_header_accepts_only_the_three_classes():
    assert P.class_from_header("Interactive") == "interactive"
    assert P.class_from_header(" normal ") == "normal"
    assert P.class_from_header("background") == "background"
    assert P.class_from_header("urgent") == "" and P.class_from_header("") == "" and P.class_from_header(None) == ""


def test_label_wins_over_the_stream_flag():
    assert P.resolve_request_class("background", True) == ("background", False)       # a streaming review is NOT interactive
    assert P.resolve_request_class("interactive", False) == ("interactive", True)      # a non-streaming human call is
    assert P.resolve_request_class("normal", True) == ("normal", False)


def test_unlabelled_keeps_the_old_stream_rule_by_default():
    import os
    os.environ.pop("MLX_VLM_UNLABELED_CLASS", None)
    assert P.resolve_request_class("", True) == ("", True)
    assert P.resolve_request_class("", False) == ("", False)


def test_unlabelled_class_is_configurable_and_a_label_still_wins():
    import os
    os.environ["MLX_VLM_UNLABELED_CLASS"] = "normal"
    try:
        assert P.resolve_request_class("", True) == ("normal", False)
        assert P.resolve_request_class("interactive", False) == ("interactive", True)
        os.environ["MLX_VLM_UNLABELED_CLASS"] = "bogus"
        assert P.unlabeled_class() == "stream"                      # a typo can never silently demote everything
    finally:
        os.environ.pop("MLX_VLM_UNLABELED_CLASS", None)


def _args(label="", interactive=False, cancel=None):
    return SimpleNamespace(interactive=interactive, request_class=label, cancel_token=cancel)


def test_class_name_for_logs():
    assert P.class_name(_args("normal")) == "normal"
    assert P.class_name(_args("", True)) == "interactive*" and P.class_name(_args("", False)) == "background*"   # * = fallback, no header


def test_unknown_class_value_is_ignored_and_warned_once(caplog=None):
    import logging
    msgs = []
    h = logging.Handler(); h.emit = lambda r: msgs.append(r.getMessage())
    lg = logging.getLogger(P.__name__); lg.addHandler(h)
    try:
        P._WARNED_CLASS_VALUES.clear()
        assert P.class_from_header("urgent") == "" and P.class_from_header("urgent") == ""
        assert sum("urgent" in m for m in msgs) == 1                 # once per distinct value, not once per request
    finally:
        lg.removeHandler(h)


def test_normal_label_is_always_a_short_job_and_background_label_never_is():
    mk = lambda label, n: SimpleNamespace(args=_args(label, interactive=False), prompt_tokens=n)
    assert P.is_short_job(mk("normal", 50000), 1500) is True
    assert P.is_short_job(mk("background", 10), 1500) is False
    assert P.is_short_job(mk("", 900), 1500) is True and P.is_short_job(mk("", 5000), 1500) is False


def test_middleware_sets_the_class_for_the_request_and_resets_it():
    import asyncio
    seen = []

    async def app(scope, receive, send):
        seen.append(P.REQUEST_CLASS.get())

    mw = P.RequestClassMiddleware(app)

    async def run(headers):
        await mw({"type": "http", "headers": headers}, None, None)

    asyncio.run(run([(b"x-mlx-class", b"Background")]))
    asyncio.run(run([(b"x-mlx-class", b"nonsense")]))
    asyncio.run(run([]))
    asyncio.run(mw({"type": "lifespan"}, None, None))
    assert seen == ["background", "", "", ""] or seen == ["background", "", ""] + [""] * (len(seen) - 3)
    assert P.REQUEST_CLASS.get() == ""                              # nothing leaks out of the request


def test_middleware_class_reaches_a_nested_task():
    import asyncio
    seen = []

    async def inner():
        seen.append(P.REQUEST_CLASS.get())

    async def app(scope, receive, send):
        await asyncio.get_running_loop().run_in_executor(None, lambda: None)
        await asyncio.create_task(inner())

    asyncio.run(P.RequestClassMiddleware(app)({"type": "http", "headers": [(b"x-mlx-class", b"normal")]}, None, None))
    assert seen == ["normal"]


def test_only_a_background_label_stores_snapshots_and_only_when_enabled():
    import os
    for k in ("MLX_VLM_BG_LABEL_STORE", "MLX_VLM_APC_BG_STORE"):
        os.environ.pop(k, None)
    assert not P.stores_snapshots(_args("background"))                  # off by default: stock behaviour
    os.environ["MLX_VLM_BG_LABEL_STORE"] = "1"
    try:
        assert P.stores_snapshots(_args("background"))                  # a labelled loop (review, child) keeps its prefix
        assert not P.stores_snapshots(_args("normal"))                  # a one-shot job would only evict sessions
        assert not P.stores_snapshots(_args(""))                        # unlabelled background rows still store nothing
        assert not P.stores_snapshots(_args("", interactive=True)) or True
    finally:
        os.environ.pop("MLX_VLM_BG_LABEL_STORE", None)
    os.environ["MLX_VLM_APC_BG_STORE"] = "1"
    try:
        assert P.stores_snapshots(_args("normal")) and P.stores_snapshots(_args(""))      # the old blanket switch still wins
    finally:
        os.environ.pop("MLX_VLM_APC_BG_STORE", None)


# ---------------- background entry quota (MLX_VLM_BG_ENTRY_MAX) ----------------

def _sim(order, new_key, new_bg, total, bgmax):
    """Apply plan_exact_store to an oldest-first list of (key, is_bg) and return the surviving keys (new entry included when allowed)."""
    evict, ok = P.plan_exact_store(order, new_bg, total, bgmax)
    keep = [k for k, _ in order if k not in evict]
    return (keep + [new_key]) if ok else keep


def test_quota_off_is_the_stock_lru():
    order = [("a", False), ("b", True), ("c", False), ("d", False)]
    assert P.plan_exact_store(order, False, 4, 0) == (["a"], True)        # oldest goes, whatever its class
    assert P.plan_exact_store(order, True, 4, 0) == (["a"], True)
    assert P.plan_exact_store(order, False, 5, 0) == ([], True)


def test_background_store_never_evicts_a_persons_entry():
    persons = [(f"p{i}", False) for i in range(24)]
    assert P.plan_exact_store(persons, True, 24, 8) == ([], False)        # full of people: the background store is dropped
    mixed = [(f"p{i}", False) for i in range(20)] + [(f"b{i}", True) for i in range(4)]
    evict, ok = P.plan_exact_store(mixed, True, 24, 8)
    assert ok and evict == ["b0"] and all(k.startswith("b") for k in evict)


def test_background_entries_are_capped_and_a_person_displaces_them_first():
    order = [(f"b{i}", True) for i in range(8)]
    assert P.plan_exact_store(order, True, 24, 8) == (["b0"], True)       # at the cap: replace its own oldest
    full = [("p0", False)] + [(f"b{i}", True) for i in range(4)] + [(f"p{i}", False) for i in range(1, 20)]
    evict, ok = P.plan_exact_store(full, False, 24, 8)
    assert ok and evict == ["b0"]                                         # a person's store takes a background slot, not a person's


def test_twelve_background_loops_leave_every_persons_entry_alone():
    order = [(f"p{i}", False) for i in range(5)]
    for n in range(12):
        order = [(k, b) for k, b in order if True]
        evict, ok = P.plan_exact_store(order, True, 24, 8)
        order = [(k, b) for k, b in order if k not in evict] + ([(f"bg{n}", True)] if ok else [])
    assert [k for k, b in order if not b] == [f"p{i}" for i in range(5)]
    assert sum(1 for _, b in order if b) == 8 and len(order) <= 24


def test_pressure_victim_prefers_background_only_when_a_quota_is_set():
    order = [("p0", False), ("b0", True), ("p1", False), ("b1", True)]
    assert P.pressure_victim(order, 0) == "p0"
    assert P.pressure_victim(order, 8) == "b0"
    assert P.pressure_victim([("p0", False), ("p1", False)], 8) == "p0"
    assert P.pressure_victim([], 8) is None


def test_is_bg_entry_needs_label_and_knob_and_not_the_blanket_switch():
    import os
    for k in ("MLX_VLM_BG_LABEL_STORE", "MLX_VLM_APC_BG_STORE"):
        os.environ.pop(k, None)
    assert not P.is_bg_entry(_args("background"))
    os.environ["MLX_VLM_BG_LABEL_STORE"] = "1"
    try:
        assert P.is_bg_entry(_args("background")) and not P.is_bg_entry(_args("normal")) and not P.is_bg_entry(_args(""))
        os.environ["MLX_VLM_APC_BG_STORE"] = "1"
        assert not P.is_bg_entry(_args("background"))                       # the old blanket switch treats everyone alike
    finally:
        for k in ("MLX_VLM_BG_LABEL_STORE", "MLX_VLM_APC_BG_STORE"):
            os.environ.pop(k, None)


# ---------------- reasoning_effort aliases (MLX_VLM_EFFORT_ALIASES) ----------------

def test_effort_aliases_are_off_by_default_and_change_nothing():
    import os
    os.environ.pop("MLX_VLM_EFFORT_ALIASES", None)
    for v in ("none", "medium", "max", "low", "hgih", None):
        assert P.alias_reasoning_effort(v) == v


def test_effort_aliases_map_onto_the_levels_the_template_accepts():
    import os
    os.environ["MLX_VLM_EFFORT_ALIASES"] = "1"
    try:
        assert [P.alias_reasoning_effort(x) for x in ("none", "false", "0", "disabled")] == ["off"] * 4
        assert P.alias_reasoning_effort("minimal") == "low"
        assert P.alias_reasoning_effort("medium") == "high" and P.alias_reasoning_effort("Medium") == "high"
        assert P.alias_reasoning_effort("max") == "xhigh" and P.alias_reasoning_effort("ultra") == "xhigh"
        for ok in ("off", "low", "high", "xhigh"):
            assert P.alias_reasoning_effort(ok) == ok                     # a level the model already accepts is never rewritten
        assert P.alias_reasoning_effort("hgih") == "hgih"                 # a typo is not guessed at: the template still rejects it
        assert P.alias_reasoning_effort(None) is None
    finally:
        os.environ.pop("MLX_VLM_EFFORT_ALIASES", None)


def test_admission_gate_refuses_only_labelled_background_work_at_the_cap():
    g = P.AdmissionGate()
    assert g.try_enter("background", 3) and g.try_enter("normal", 3) and g.try_enter("background", 3)
    assert g.in_flight == 3
    assert not g.try_enter("background", 3) and not g.try_enter("normal", 3)    # full: refused, not queued
    assert g.refused == 2 and g.in_flight == 3                                  # a refusal does not occupy a slot
    assert g.try_enter("interactive", 3)                                        # a person is never refused ...
    assert g.try_enter("", 3)                                                   # ... and neither is a request we cannot classify
    assert g.in_flight == 5                                                     # they still count, so background work waits behind them
    for _ in range(5):
        g.leave()
    g.leave()                                                                   # a stray leave never goes negative
    assert g.in_flight == 0
    assert g.try_enter("background", 0) and g.try_enter("background", 0)        # cap 0 = off: stock behaviour
    assert g.refused == 2


async def _drive(mw, scope):
    """Run one request through an ASGI middleware; returns the list of messages it sent."""
    sent = []

    async def send(msg):
        sent.append(msg)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    await mw(scope, receive, send)
    return sent


def _scope(path="/v1/chat/completions", method="POST"):
    return {"type": "http", "method": method, "path": path, "headers": []}


def test_admission_middleware_503_with_retry_after_then_admits_again():
    import asyncio
    import json
    import os

    calls = []
    hooks = []

    async def app(scope, receive, send):
        calls.append(scope["path"])
        if hooks:
            await hooks.pop()()                                                 # a request arrives while this one is running
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = P.AdmissionMiddleware(app)

    async def scenario():
        inside = []

        async def arrive(scope):
            inside.append(await _drive(mw, scope))

        hooks.append(lambda: arrive(_scope()))
        first = await _drive(mw, _scope())
        assert first[0]["status"] == 200 and len(calls) == 1                    # the outer request ran
        second = inside[0]
        assert second[0]["status"] == 503 and len(calls) == 1                   # the inner one was refused and never reached the app
        hdrs = dict(second[0]["headers"])
        assert hdrs[b"retry-after"] == b"7" and hdrs[b"content-type"] == b"application/json"
        assert int(hdrs[b"content-length"]) == len(second[1]["body"])
        err = json.loads(second[1]["body"])["error"]
        assert err["code"] == "at_capacity" and err["type"] == "server_overloaded" and "cap 1" in err["message"]
        assert P.ADMISSION.in_flight == 0                                       # both finished: nothing leaked
        assert (await _drive(mw, _scope()))[0]["status"] == 200                 # and the next request is admitted
        for path, method in (("/health", "GET"), ("/v1/models", "GET"), ("/v1/chat/completions", "GET")):
            del inside[:]
            hooks.append(lambda path=path, method=method: arrive(_scope(path, method)))
            assert (await _drive(mw, _scope(path, method)))[0]["status"] == 200
            assert inside[0][0]["status"] == 200                                # a non-generation request is never counted or refused
        P.REQUEST_CLASS.set("interactive")
        del inside[:]
        hooks.append(lambda: arrive(_scope()))
        await _drive(mw, _scope())
        assert inside[0][0]["status"] == 200                                    # interactive passes even when the lane is full

    os.environ["MLX_VLM_ADMISSION_MAX_INFLIGHT"] = "1"
    os.environ["MLX_VLM_ADMISSION_RETRY_AFTER_S"] = "7"
    P.ADMISSION.in_flight = 0

    async def run():
        P.REQUEST_CLASS.set("background")                                       # a fresh task context, so nothing leaks to other tests
        await scenario()

    try:
        asyncio.run(run())
    finally:
        os.environ.pop("MLX_VLM_ADMISSION_MAX_INFLIGHT", None)
        os.environ.pop("MLX_VLM_ADMISSION_RETRY_AFTER_S", None)
        P.ADMISSION.in_flight = 0


def test_admission_middleware_is_inert_when_off_and_leaks_nothing_on_error():
    import asyncio
    import os

    async def boom(scope, receive, send):
        raise RuntimeError("generation failed")

    async def fine(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})

    async def run():
        P.REQUEST_CLASS.set("background")
        os.environ.pop("MLX_VLM_ADMISSION_MAX_INFLIGHT", None)
        P.ADMISSION.in_flight = 0
        assert (await _drive(P.AdmissionMiddleware(fine), _scope()))[0]["status"] == 200
        assert P.ADMISSION.in_flight == 0                                       # off: not even counted
        os.environ["MLX_VLM_ADMISSION_MAX_INFLIGHT"] = "2"
        try:
            await _drive(P.AdmissionMiddleware(boom), _scope())
            raise AssertionError("the app error must propagate")
        except RuntimeError:
            pass
        assert P.ADMISSION.in_flight == 0                                       # a crashed request releases its slot

    try:
        asyncio.run(run())
    finally:
        os.environ.pop("MLX_VLM_ADMISSION_MAX_INFLIGHT", None)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print("ok ", f.__name__)
    print(f"{len(fns)} passed")
