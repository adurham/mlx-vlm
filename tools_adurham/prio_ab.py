#!/usr/bin/env python3
"""usage: prio_ab.py PORT MODEL LABEL SCENARIO[,SCENARIO...]
Scenarios replay what the live lane sees. bg = stream=False (memory/review/search jobs), inter = stream=True (a user's session).
  replay   t=0 bg long decode; t=1 two bg cold 18K prefills; t=3 INTERACTIVE cold 37K.  (the 14:06 incident)
  two      t=0 bg cold 18K; t=2 interactive cold 30K; t=3 interactive cold 30K.
  flood    six bg cold 18K at once (throughput cost of the reserve)
  protect  interactive A decodes 500 tokens; at t=8 interactive B cold 17K arrives -> A's decode rate must stay >= 30 tok/s
  alone    one interactive cold 37K on an idle server (the floor)
  sharedprefix three NEW sessions with one shared 12K system prompt: does session 2/3's first request skip it?
  cachekeep interactive turn 1 (17K), five one-shot bg jobs, then turn 2 extends turn 1: should be a ~1 s cache hit
Prompts are unique per (LABEL, scenario, name) so nothing is a cache hit unless intended."""
import http.client, json, random, sys, threading, time, zlib

PORT, MODEL, LABEL = int(sys.argv[1]), sys.argv[2], sys.argv[3]
SCEN = sys.argv[4].split(",")
W = "alpha bravo cedar delta ember fjord grove haven ivory jaguar kelp lumen mango nectar onyx prism quartz raven sable tundra".split()


def doc(n, seed):
    r = random.Random(seed)
    return " ".join(r.choice(W) + str(r.randint(0, 999)) for _ in range(int(n / 4.38)))   # measured: ~4.38 tokens per word+number unit


def seed_for(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


CLS = {}      # request name -> X-MLX-Class value (empty or missing = send no header); filled by each scenario


def hdrs(name):
    h = {"Content-Type": "application/json"}
    if CLS.get(name):
        h["X-MLX-Class"] = CLS[name]
    return h


def call(name, prompt, max_tokens, stream, out, t0, temperature=0.6):
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": "off", "stream": stream,
            "messages": [{"role": "user", "content": prompt}]}
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1200)
    t_sent = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(body), hdrs(name))
    r = c.getresponse()
    rec = {"sent": t_sent - t0, "status": r.status}
    if not stream:
        data = json.loads(r.read()); rec["done"] = time.time() - t0
        rec["tokens"] = data.get("usage", {}).get("completion_tokens", 0)
    else:
        first = None; n = 0; last = None
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            try:
                d = json.loads(line[5:])
            except Exception:
                continue
            ch = (d.get("choices") or [{}])[0].get("delta", {})
            if ch.get("content") or ch.get("reasoning_content") or ch.get("tool_calls"):
                now = time.time()
                if first is None:
                    first = now
                n += 1; last = now
        rec["ttft"] = (first - t_sent) if first else None
        rec["done"] = time.time() - t0
        rec["chunks"] = n
        rec["decode_tps"] = (n - 1) / (last - first) if first and last and last > first and n > 1 else None
    out[name] = rec


def call_timeout(name, prompt, max_tokens, timeout_s, out, t0):
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0.6, "reasoning_effort": "off", "stream": False,
            "messages": [{"role": "user", "content": prompt}]}
    import socket
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout_s)
    t_sent = time.time(); rec = {"sent": t_sent - t0}
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body), hdrs(name))
        r = c.getresponse(); data = json.loads(r.read())
        rec["status"] = r.status; rec["done"] = time.time() - t0; rec["tokens"] = data.get("usage", {}).get("completion_tokens", 0)
        rec["outcome"] = f"answered in {rec['done'] - rec['sent']:.1f}s"
    except (socket.timeout, TimeoutError):
        rec["status"] = "timeout"; rec["done"] = time.time() - t0; rec["outcome"] = f"CLIENT GAVE UP after {timeout_s:.0f}s"
        try: c.close()
        except Exception: pass
    out[name] = rec


def run(scn_full):
    scn = scn_full.split("#")[0]      # "memwith40k#2" = same scenario, different prompts (no cache hits across reps)
    t0 = time.time(); out = {}; th = []
    CLS.clear()                       # labels are per scenario: a leftover label would silently make "unlabelled" runs labelled

    def go(at, name, tokens, stream, ctx, seedname, temperature=0.6, task="Summarize the key point in one sentence."):
        def body():
            time.sleep(max(0, at - (time.time() - t0)))
            p = (("[notes]\n" + doc(ctx, seed_for(LABEL, scn_full, seedname)) + "\n\n") if ctx else "") + task
            call(name, p, tokens, stream, out, t0, temperature)
        t = threading.Thread(target=body); t.start(); th.append(t)

    long_task = "Write a very long, detailed essay (at least 1500 words) about the history of the bicycle."
    if scn == "replay":
        go(0, "bg_decode", 1500, False, 0, "a", task=long_task)
        go(1, "bg_cold_1", 300, False, 18000, "b")
        go(1.2, "bg_cold_2", 300, False, 18000, "c")
        go(3, "INTERACTIVE_37K", 64, True, 37000, "i")
    elif scn == "two":
        go(0, "bg_cold", 200, False, 18000, "b")
        go(2, "INTER_30K_a", 64, True, 30000, "i1")
        go(3, "INTER_30K_b", 64, True, 30000, "i2")
    elif scn == "flood":
        for k in range(6):
            go(0.2 * k, f"bg_{k}", 200, False, 18000, f"f{k}")
    elif scn == "protect":
        go(0, "INTER_A_decoder", 500, True, 0, "a", task=long_task)
        go(8, "INTER_B_cold_17K", 32, True, 17000, "b")
    elif scn == "memmix":
        # two long background reviews hold the slots (18K prefill + long decode), then short memory-extraction jobs arrive every 3 s
        # from a client that gives up after 30 s; a user's interactive request arrives at t=12.
        go(0, "bg_long_1", 1500, False, 18000, "m1", task=long_task)
        go(0.5, "bg_long_2", 1500, False, 18000, "m2", task=long_task)
        for k in range(4):
            def mk(k=k):
                time.sleep(max(0, 4 + 3 * k - (time.time() - t0)))
                call_timeout(f"short_mem_{k}", doc(900, seed_for(LABEL, scn_full, "s", k)) + "\n\nList two facts worth remembering.", 150, 30, out, t0)
            t = threading.Thread(target=mk); t.start(); th.append(t)
        go(12, "INTERACTIVE_9K", 32, True, 9000, "i")
    elif scn == "disco":
        # a background client gives up after 5 s while the server is busy. How much work does the server still do for it?
        go(0, "bg_long_1", 1200, False, 18000, "d1", task=long_task)
        go(0.5, "bg_long_2", 1200, False, 18000, "d2", task=long_task)
        def gone():
            time.sleep(max(0, 3 - (time.time() - t0)))
            call_timeout("QUEUED_then_gone_5s", doc(12000, seed_for(LABEL, scn_full, "g")) + "\n\nWrite a very long detailed essay about rivers (1500 words).", 1500, 5, out, t0)
        t = threading.Thread(target=gone); t.start(); th.append(t)
        def gone2():
            time.sleep(max(0, 20 - (time.time() - t0)))
            call_timeout("RUNNING_then_gone_5s", doc(900, seed_for(LABEL, scn_full, "g2")) + "\n\nWrite a very long detailed essay about mountains (1500 words).", 1500, 5, out, t0)
        t = threading.Thread(target=gone2); t.start(); th.append(t)
    elif scn == "midgone":
        # idle server. A background client gets a slot at once, decodes, then hangs up after 6 s. Does the server stop (Generation cancelled),
        # and does a request sent right after get the slot back immediately?
        def gone():
            call_timeout("RUNNING_then_gone_6s", doc(900, seed_for(LABEL, scn_full, "g")) + "\n\nWrite a very long detailed essay about rivers (1500 words).", 1500, 6, out, t0)
        t = threading.Thread(target=gone); t.start(); th.append(t)
        go(8, "after_1", 64, False, 0, "a1", task="Say OK.")
        go(8.2, "after_2", 64, False, 0, "a2", task="Say OK.")
        go(8.4, "after_3", 64, False, 0, "a3", task="Say OK.")
    elif scn == "memwith40k":
        # the pattern measured live: a memory-extraction call (short, background, 30 s client) is sent ~0.3 s before the user's own turn,
        # which is a COLD ~40K prefill. Two more extractions follow while that prefill is still running.
        def mem(at, name, ctx, toks, seed):
            def body():
                time.sleep(max(0, at - (time.time() - t0)))
                call_timeout(name, doc(ctx, seed_for(LABEL, scn_full, seed)) + "\\n\\nList the facts worth remembering, one per line.", toks, 30, out, t0)
            t = threading.Thread(target=body); t.start(); th.append(t)
        mem(0.0, "mem_1_1000tok", 1000, 300, "m1")
        go(0.3, "USER_TURN_cold_40K", 64, True, 40000, "u")
        mem(7.0, "mem_2_2500tok", 2500, 300, "m2")
        mem(14.0, "mem_3_1000tok", 1000, 300, "m3")
    elif scn == "extract_lat":
        # no client timeout here (900 s): record the true end-to-end latency of an extraction that arrives X s into a cold ~51K prefill
        # (X = 0.3 co-start, 1, 10, 20, 40) and of a 18K-token pre-compress-sized one at 10 s. Streaming = the review (cold, 51K).
        go(0, "REVIEW_cold_51K", 64, True, 51000, "rv")
        for k, (at, ctx, toks) in enumerate(((0.3, 1000, 300), (1.0, 1600, 400), (10.0, 1600, 400), (20.0, 2200, 400), (40.0, 1000, 300), (10.5, 18000, 700))):
            def mk(k=k, at=at, ctx=ctx, toks=toks):
                time.sleep(max(0, at - (time.time() - t0)))
                call_timeout(f"extract_at_{at:>4}s_{ctx}tok_gen{toks}", doc(ctx, seed_for(LABEL, scn_full, "x", k)) + "\\n\\nList the facts worth remembering, one per line.", toks, 900, out, t0)
            t = threading.Thread(target=mk); t.start(); th.append(t)
    elif scn in ("labels", "unlabelled"):
        # the production pattern. A STREAMING background review (cold 40K) and a non-streaming memory extraction 0.3 s later, then a
        # non-streaming human-style call at t=12. "labels" sends X-MLX-Class (review=background, extraction=normal, human=interactive);
        # "unlabelled" sends nothing, so the old stream-flag rule decides.
        if scn == "labels":
            CLS.update({"REVIEW_stream_40K": "background", "EXTRACT_a": "normal", "EXTRACT_b": "normal", "HUMAN_nonstream_9K": "interactive"})
        go(0, "REVIEW_stream_40K", 64, True, 40000, "lr")
        for nm, at, ctx, tag in (("EXTRACT_a", 0.3, 1500, "ea"), ("EXTRACT_b", 20.0, 2200, "eb")):
            def mk(nm=nm, at=at, ctx=ctx, tag=tag):
                time.sleep(max(0, at - (time.time() - t0)))
                call_timeout(nm, doc(ctx, seed_for(LABEL, scn_full, tag)) + "\n\nList the facts worth remembering, one per line.", 300, 300, out, t0)
            t = threading.Thread(target=mk); t.start(); th.append(t)
        go(12, "HUMAN_nonstream_9K", 32, False, 9000, "h")
    elif scn in ("stack", "stackunl"):
        # three STREAMING background reviews (cold 20K each) fill every slot, then a non-streaming human-style call (cold 9K) arrives.
        # labelled: reviews=background so one slot stays reserved and the human is admitted at once; unlabelled (the old rule): the three
        # streaming reviews all count as interactive, take all three slots, and the human waits for one of them to finish.
        if scn == "stack":
            CLS.update({"REVIEW_1": "background", "REVIEW_2": "background", "REVIEW_3": "background", "HUMAN_nonstream_9K": "interactive"})
        for k in range(3):
            go(0.4 * k, f"REVIEW_{k+1}", 64, True, 20000, f"sr{k}")
        go(14, "HUMAN_nonstream_9K", 32, False, 9000, "sh")
    elif scn in ("human", "humanunl"):
        # the case labels exist for: a user's STREAMING session arrives while two streaming reviews (cold 40K) prefill. By the old
        # rule all three are "interactive" and the user queues FIFO behind both reviews; labelled, the reviews are background.
        if scn == "human":
            CLS.update({"REVIEW_1": "background", "REVIEW_2": "background", "HUMAN_stream_9K": "interactive"})
        go(0, "REVIEW_1", 64, True, 40000, "hr0")
        go(0.4, "REVIEW_2", 64, True, 40000, "hr1")
        go(14, "HUMAN_stream_9K", 32, True, 9000, "hh")
    elif scn in ("chain_background", "chain_normal", "chain_interactive", "chain_none"):
        # a review / delegated child is a LOOP: call 2's prompt extends call 1's (same prefix + a tool result). If the server stores no
        # snapshot for the class the loop is labelled with, call 2 re-prefills the whole prompt cold. Idle server, 20K prompt, sequential.
        lab = scn.split("_", 1)[1]
        if lab != "none":
            CLS.update({"turn1": lab, "turn2": lab, "turn3": lab})
        P = "[notes]\n" + doc(20000, seed_for(LABEL, scn_full, "chain")) + "\n\nSummarize the key point in one sentence."
        call("turn1", P, 32, False, out, t0)
        call("turn2", P + "\n\n[tool result] ok\n\nNow reply with one word.", 32, False, out, t0)
        call("turn3", P + "\n\n[tool result] ok\n\nNow reply with one word.\n\n[tool result] ok again\n\nAnd again.", 32, False, out, t0)
    elif scn in ("keepbg5", "keepbg12"):
        # does a labelled-background LOOP evict a person's prefix? interactive turn 1 (8K), then N labelled-background loops of 2 calls each
        # (9K prompt, call 2 extends call 1: the most snapshot-hungry shape), then the person's turn 2 must still be a ~1 s cache hit.
        n = int(scn[6:])
        P = "[notes]\n" + doc(8000, seed_for(LABEL, scn_full, "sess")) + "\n\nSummarize the key point in one sentence."
        CLS["turn1_person"] = "interactive"; CLS["turn2_person"] = "interactive"
        call("turn1_person", P, 32, True, out, t0)
        def loop(k):
            q = "[notes]\n" + doc(9000, seed_for(LABEL, scn_full, "bgloop", k)) + "\n\nSummarize the key point in one sentence."
            CLS[f"bg{k}_a"] = "background"; CLS[f"bg{k}_b"] = "background"
            call(f"bg{k}_a", q, 24, False, out, t0)
            call(f"bg{k}_b", q + "\n\n[tool result] ok\n\nOne word.", 24, False, out, t0)
        ts = [threading.Thread(target=loop, args=(k,)) for k in range(n)]
        [t.start() for t in ts]; [t.join() for t in ts]
        call("turn2_person", P + "\n\nNow reply with the single word OK.", 32, True, out, t0)
    elif scn == "alone":
        go(0, "INTERACTIVE_37K", 64, True, 37000, "i")
    if scn == "sharedprefix":
        # three different NEW sessions that share the same 12K system prompt + tool block but have different 6K task bodies.
        # With a working shared-prefix checkpoint the 3rd (and 2nd) session's cold first request should skip most of the 12K.
        SYS = "[system prompt and tools]\n" + doc(12000, seed_for("shared-system", scn))
        for k in range(3):
            body = SYS + "\n\n[task " + str(k) + "]\n" + doc(6000, seed_for(LABEL, scn_full, "task", k)) + "\n\nSummarize the key point in one sentence."
            call(f"session{k+1}_first_request", body, 24, True, out, t0)
        for t in th:
            t.join()
    if scn == "cachekeep":
        # an interactive session's turn 1, a burst of one-shot background jobs, then the session's turn 2 (prompt extends turn 1):
        # turn 2 should come back from the prefix cache in ~1 s; if background jobs evicted the snapshot it is a full cold prefill.
        P = "[notes]\n" + doc(8000, seed_for(LABEL, scn_full, "sess")) + "\n\nSummarize the key point in one sentence."
        call("turn1_cold", P, 32, True, out, t0)
        for k in range(5):
            go(0, f"bg_{k}", 40, False, 9000, f"cb{k}")
        for t in th:
            t.join()
        th.clear()
        call("turn2_after_bg", P + "\n\nNow reply with the single word OK.", 32, True, out, t0)
    for t in th:
        t.join()
    print(f"\n== {LABEL} / {scn}  (wall {time.time() - t0:.0f}s)")
    for name, r in sorted(out.items(), key=lambda kv: kv[1]["sent"]):
        bits = [f"sent t+{r['sent']:4.1f}s", f"done t+{r['done']:5.1f}s", f"HTTP {r['status']}"]
        if "outcome" in r:
            bits.append(r["outcome"])
        if "ttft" in r:
            bits.insert(1, f"TTFT {r['ttft']:5.1f}s" if r["ttft"] is not None else "TTFT none")
            if r.get("decode_tps"):
                bits.append(f"decode {r['decode_tps']:.1f} tok/s")
        print("  " + f"{name:18s} " + " | ".join(bits), flush=True)


# warm kernels with something tiny, never a prefix of any scenario prompt
c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
c.request("POST", "/v1/chat/completions", json.dumps({"model": MODEL, "max_tokens": 8, "temperature": 0, "reasoning_effort": "off",
          "messages": [{"role": "user", "content": "Say hi."}]}), {"Content-Type": "application/json"})
c.getresponse().read()
for s in SCEN:
    run(s)
    time.sleep(3)
