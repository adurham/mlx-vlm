# adurham/mlx-vlm — fork notes

Fork of [Neywa-Labs/mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm). It exists to carry the patches that let one Mac
Studio serve **Qwen4-35B-A3B** (oQ8e + MTP) to several concurrent agent sessions. Deployed by the `studio_llm` Ansible
role in `adurham/homelab`.

## Branches and tags

| Ref | What |
|---|---|
| `main` | Untouched mirror of upstream `main`. Never commit here. |
| `patched` | Upstream release tag + one commit per patch below. Rebased onto each new upstream tag. |
| `v0.8.3+adurham.N` | Immutable release tags cut from `patched`. **Deploy only from these**; a rebase orphans bare SHAs. |

Version string is PEP 440 local-version style: `0.8.3+adurham.1`. `mlx_vlm/version.py` carries it, so
`pip show mlx-vlm` and `direct_url.json` both identify the exact build.

## Patches (each is a no-op with its env var unset)

| # | Commit subject | Env var | Default (= stock) | Why |
|---|---|---|---|---|
| 1 | qwen4: render prompts with the model's own tokenizer chat template | — | — | Qwen4 checkpoints ship no `chat_template`; without this the model continues the prompt instead of answering. Scoped to tokenizers named `Qwen4*`. |
| 2 | server: `MLX_VLM_PIN_MODEL` | `MLX_VLM_PIN_MODEL=<path>` | unset | A request naming any other model returns HTTP 404 instead of unloading the live model for everyone. |
| 3 | generate: `MLX_VLM_PREFILL_CAP_ACTIVE` | `MLX_VLM_PREFILL_CAP_ACTIVE=<tokens>` | 256 | Tunable prefill chunk while rows are decoding. |
| 4 | server: `MLX_VLM_DECODE_PER_PREFILL` | `MLX_VLM_DECODE_PER_PREFILL=<K>` | 1 | K decode steps per prefill chunk. Decoding session during a peer's 17K prefill: ~9 → ~31–39 tok/s. |
| 5 | speculative: qwen4 MTP drafter for `qwen4` / `qwen4_moe` | — | — | Registers the existing `qwen4_exp` MTP splitter for the qwen4 model types and relaxes the drafter's `startswith("qwen4_exp")` check. |

| 6 | server: interactive-first scheduling + prefix-cache hygiene | `MLX_VLM_PRIORITY_QUEUE=1`, `MLX_VLM_INTERACTIVE_RESERVE=N`, `MLX_VLM_BG_DECODE_PER_PREFILL=K`, `MLX_VLM_BG_MAX_WAIT_S`, `MLX_VLM_PREFILL_SOLO_MIN`, `MLX_VLM_APC_CHECKPOINTS_PER_REQUEST`, `MLX_VLM_APC_BG_STORE` | all unset | A streaming request (`stream=true`, a user's live session) is admitted before non-streaming background jobs (memory/review/search), keeps `N` slots free of background work, is prefilled alone at the full chunk size, and a background row never stores prefix-cache snapshots. Logs `class=` and `queue_wait=` on `Prefill started`. Measured on Studio 2: a user's cold 37K request behind two background prefills 92 s -> 46 s; two simultaneous users 67 s -> 38 s; a session's next turn after 5 background jobs 6.5 s -> 1.8 s. With the vars unset behaviour is byte-identical to stock (91.9 s vs 92.0 s in the same replay). |

| 7 | server: short background jobs get a slot; drop work for clients that left | `MLX_VLM_SMALL_PROMPT_TOKENS=N`, `MLX_VLM_SHORT_RESERVE=N`, `MLX_VLM_CANCEL_ON_DISCONNECT=1`, `MLX_VLM_BG_MAX_WAIT_S` (~25) | all unset | After patch 6 a user's request waits ~1 s, but two long review jobs held every background slot, so ~900-token memory extractions waited 76-131 s and Hermes' 30 s aux timeout fell back to cloud. A background prompt of at most N tokens is a short job: it queues ahead of long ones, may use `SHORT_RESERVE` slots that long jobs cannot take, and never takes the slot kept for a user. With `CANCEL_ON_DISCONNECT=1` a non-streaming request whose client has gone is dropped from the queue, or stopped mid-decode (HTTP 499) instead of finishing for nobody; disconnects are read from the ASGI receive channel because `Request.is_disconnected()` is blind behind `@app.middleware("http")`. Measured on Studio 2: four short extractions behind two long reviews 0 of 4 -> 4 of 4 under 30 s (22-28 s); a user's wait stayed 0-1.4 s; a running request stopped at ~250 of 1,500 tokens when its client left. |
| 8 | server: `MLX_VLM_PROTECT_SHORT` (tested, NOT enabled in production) | `MLX_VLM_PROTECT_SHORT=1`, `MLX_VLM_PROTECT_SHORT_MAX_TOKENS` (600) | unset | While a short background job is decoding (up to N tokens), a peer's prefill yields to it as it does for a user's decode. Fixes the live pattern where Hermes sends a memory extraction ~0.3 s before the user's own cold 38-51K turn: the extraction decoded at 3.7 tok/s and its 30 s client gave up (Studio 2: timeout -> 9.5 s answer). Costs the user's cold turn +3 s (35.2 -> 38.1 s) in that pattern and up to +13 s (46 -> 59 s) when a short-prompt job writes a long answer; unbounded it cost +30 s. It does not help an extraction that arrives DURING a prefill: the engine admits no new row while a prompt batch is mid-prefill. Left off because first-request latency is the priority. |
| 9 | server: explicit request class (`X-MLX-Class`) | header `X-MLX-Class: interactive\|normal\|background` (sent by the client); `MLX_VLM_UNLABELED_CLASS=stream\|normal\|interactive\|background` | stream | The client says what a request is instead of the server guessing from `stream`. `interactive` = a human waits (admitted first, protected decode); `normal` = a job with a deadline (memory extraction, a delegated child; short lane); `background` = nobody waits (post-turn review). An unlabelled request keeps the old rule (stream=True -> interactive), so deploying this alone changes nothing. Unknown values are ignored. Pure-ASGI middleware, outermost, so it also reaches BaseHTTPMiddleware layers. |
| 10 | server: background loops keep their prefix, inside a quota | `MLX_VLM_BG_LABEL_STORE=1`, `MLX_VLM_BG_ENTRY_MAX=N` | off | A request the client labelled `background` (a review fork, a delegated child: each turn extends the last) stores its prefix snapshots instead of re-reading the whole prompt every turn (20K prompt: turn 2 / 3 go 15.8 s / 15.9 s -> 1.6 s / 0.7 s). `BG_ENTRY_MAX` caps those entries at N of the shared `APC_CHECKPOINT_ENTRIES` slots; a background store never evicts a person's entry (it is dropped instead) and background entries are the first victims of every other store and of memory pressure. Measured: a person's cached next turn after 12 background loops stays 1.8 s with the quota (6.4 s without). Unset = stock LRU. |
| 11 | tools: `MLX_VLM_TOOL_PARSER_DEFAULT` | `MLX_VLM_TOOL_PARSER_DEFAULT=<parser name>` | unset | Qwen4 renders its chat markup in the tokenizer class and leaves `chat_template` unset, so no tool parser could be inferred and every tool call came back as raw `<tool_call>...` text in `content` with `finish_reason=stop` — an agent loop never saw a call (a delegated child sat 10+ min on its first call). When nothing can be inferred this names the parser to use (production: `qwen3_coder`). A request's own `tool_parser` and an inferable template both still win; a bad name fails loudly. Measured, same server recipe: unset = RAW TEXT, set = STRUCTURED (streaming and not). |
| 12 | server: `MLX_VLM_EFFORT_ALIASES` | `MLX_VLM_EFFORT_ALIASES=1` | off | Maps the `reasoning_effort` a client sends onto a level the model's template accepts: `none`/`false`/`0`/`disabled` -> `off`, `minimal` -> `low`, `medium` -> `high`, `max`/`ultra` -> `xhigh`. A level the model already accepts passes through, and an unknown value (a typo) still reaches the template and is rejected. Qwen4 accepts only `xhigh`/`high`/`low`/`off`, so Hermes' `none` and `medium` were HTTP 500s that silently pushed delegated children onto the cloud fallback. Measured on Qwen4: off = stock errors; on = `none` answers in 0.9 s with no thinking, `medium` = `high`. |
| 13 | server: `MLX_VLM_ADMISSION_MAX_INFLIGHT` admission cap | `MLX_VLM_ADMISSION_MAX_INFLIGHT=N`, `MLX_VLM_ADMISSION_RETRY_AFTER_S` (3) | off | At N generation requests in the server (running + queued) a NEW request the client labelled `normal` or `background` is refused at once with HTTP 503, `Retry-After` and an OpenAI-shaped body (`code: at_capacity`), instead of queueing behind full slots. Interactive and unlabelled requests are always admitted (they still count). Measured why: four delegated children behind three slots gave a 280 s queue and 46 s prefills at 23% cache hits; two gave 10 s, 1.7 s and 95%. A client with a cloud fallback (Hermes retries a 503 after Retry-After, then walks its fallback chain) is better off told "full". |
| 14 | qwen4_exp ple_storage: pread gather for the external n-gram table | manifest key `read_threads` (or `PLE_READ_THREADS`) | off | With the n-gram table on SSD (`ple_storage` view, 21.5 of the 57.8 GiB of the oQ8e checkpoint) the stock loader reads rows through memmap faults, serially: a cold 2,048-token chunk cost 1.7 s. Rows are read with `os.preadv` from a thread pool into preallocated buffers, one descriptor per shard FILE (99 instead of ~463): 0.1-0.3 s per cold chunk, bit-identical rows (3 tests + 7/7 mutants, `tests_adurham/test_ple_pread.py`). Deployed lanes: 14 of 14 answers byte-identical to the stock lane, decode 0.98-1.01x, prefill 0-9% slower, 37.0 vs 58.3 GiB at ready. |

Candidates to send upstream: 1 and 5 (pure bug/compat fixes). 2–4, 6 and 7 are policy knobs.

## Runtime settings these patches assume (set by Ansible, not by code)

```
APC_ENABLED=1 APC_DISK_ENABLED=0 APC_MEMORY_MAX_GB=16
APC_CHECKPOINT_ENTRIES=24       # 2 lets concurrent sessions evict each other's system prompt; 8 was still evicted by background jobs' own snapshots
APC_EXACT_MIN_TOKENS=1024       # 16 lets tiny aux requests evict big prompts (measured: 12 tiny requests evicted a 16.6K prompt)
MLX_VLM_DECODE_PER_PREFILL=16  MLX_VLM_PREFILL_CAP_ACTIVE=512  MLX_VLM_PIN_MODEL=<model path>
MLX_VLM_PRIORITY_QUEUE=1  MLX_VLM_INTERACTIVE_RESERVE=1  MLX_VLM_SHORT_RESERVE=1  MLX_VLM_BG_DECODE_PER_PREFILL=4  MLX_VLM_APC_CHECKPOINTS_PER_REQUEST=3
MLX_VLM_SMALL_PROMPT_TOKENS=1500  MLX_VLM_BG_MAX_WAIT_S=25  MLX_VLM_CANCEL_ON_DISCONNECT=1
--max-num-seqs 3 --draft-kind mtp --draft-block-size 3 --max-tokens 8192 --trust-remote-code
```

Measured on an M4 Max 128 GB: solo ~75 tok/s decode on code, 3 sessions generating ~33 tok/s each, ~1,250 tok/s prefill
for one prompt, ~0.3 s for a cached 16K prompt.

## Rebasing onto a new upstream release

1. `git fetch origin --tags && git checkout -B patched-next <new-tag>`
2. `git cherry-pick <the seven patch commits from patched>` — resolve, keep each patch a no-op when its env is unset.
3. `python -m pytest tests_adurham -q`
4. Tag `v<upstream>+adurham.1`, deploy to the test Studio first, never straight to production.

## Tests

`tests_adurham/` has fast unit tests that do not need a model: each patch's env-unset path is stock behaviour, and each
env-set path does what it says. Run: `python -m pytest tests_adurham -q`.
