"""usage: tool_probe.py PORT MODEL -- does a tool call come back as structured tool_calls (no request-side tool_parser)?"""
import http.client, json, sys
PORT, M = int(sys.argv[1]), sys.argv[2]
TOOLS = [{"type": "function", "function": {"name": "terminal", "description": "Run a shell command.",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
MSGS = [{"role": "user", "content": "Use the terminal tool to run `echo hello-from-tool`. Call the tool; do not answer in prose."}]
bad = 0
for stream in (False, True):
    body = {"model": M, "max_tokens": 400, "temperature": 0.2, "reasoning_effort": "low", "stream": stream, "messages": MSGS, "tools": TOOLS, "tool_choice": "auto"}
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=240); c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); calls, content, fin = None, "", None
    if not stream:
        d = json.loads(r.read()); m = d["choices"][0]["message"]; calls, content, fin = m.get("tool_calls"), m.get("content") or "", d["choices"][0].get("finish_reason")
    else:
        slots = {}
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:") or ln == "data: [DONE]": continue
            try: ch = json.loads(ln[5:])["choices"][0]
            except Exception: continue
            dl = ch.get("delta", {}); content += dl.get("content") or ""
            for t in dl.get("tool_calls") or []:
                s = slots.setdefault(t.get("index", 0), {"name": "", "args": ""}); f = t.get("function") or {}
                s["name"] += f.get("name") or ""; s["args"] += f.get("arguments") or ""
            fin = ch.get("finish_reason") or fin
        calls = list(slots.values()) or None
    ok = bool(calls) and fin == "tool_calls" and "<tool_call>" not in content
    bad += 0 if ok else 1
    print(f"stream={stream!s:5} -> {'STRUCTURED' if ok else 'RAW TEXT'} finish={fin} calls={json.dumps(calls)[:120] if calls else None} content={content[:60]!r}", flush=True)
sys.exit(bad)
