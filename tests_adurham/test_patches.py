"""Source-level checks for the adurham patches. They need no model and no GPU: they assert that each patch is present,
is gated by its env var, and that the env-unset default is the stock value. Run: python -m pytest tests_adurham -q"""
import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1] / "mlx_vlm"


def src(rel: str) -> str:
    return (ROOT / rel).read_text()


def test_all_patched_files_parse():
    for rel in (
        "prompt_utils.py", "server/app.py", "server/generation.py", "generate/ar.py",
        "speculative/drafters/mtp_split.py", "speculative/drafters/qwen4_exp_mtp/qwen4_exp_mtp.py",
    ):
        ast.parse(src(rel))


def test_prefill_cap_default_is_stock_256():
    s = src("generate/ar.py")
    assert re.search(r'os\.environ\.get\("MLX_VLM_PREFILL_CAP_ACTIVE",\s*"256"\)', s)


def test_decode_per_prefill_default_is_stock_one():
    s = src("server/generation.py")
    assert re.search(r'os\.environ\.get\("MLX_VLM_DECODE_PER_PREFILL",\s*"1"\)', s)
    # extra decode steps must only run while a prefill is in flight AND rows are decoding
    block = s[s.index("MLX_VLM_DECODE_PER_PREFILL"):][:2200]
    assert "_prompt_batch" in block and "_generation_batch" in block


def test_pin_is_gated_by_env_and_returns_404():
    s = src("server/app.py")
    i = s.index("MLX_VLM_PIN_MODEL")
    block = s[i - 200:i + 700]
    assert "if _pin and model_path != _pin" in block
    assert "404" in block and "model_not_found" in block


def test_qwen4_template_is_scoped_to_qwen4_tokenizers():
    s = src("prompt_utils.py")
    assert 'startswith("Qwen4")' in s and "QWEN4_OWN_TEMPLATE" in s


def test_qwen4_mtp_registered_for_qwen4_model_types():
    s = src("speculative/drafters/mtp_split.py")
    for t in ("qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text"):
        assert f'"{t}": "mlx_vlm.speculative.drafters.qwen4_exp_mtp.split:Qwen4ExpMTPSplitter"' in s
    d = src("speculative/drafters/qwen4_exp_mtp/qwen4_exp_mtp.py")
    assert 'startswith("qwen4")' in d and 'startswith("qwen4_exp")' not in d


def test_priority_scheduling_is_off_unless_env_enabled():
    pr = src("generate/priority.py")
    assert 'os.environ.get("MLX_VLM_PRIORITY_QUEUE", "")' in pr and "interactive_reserve() > 0" in pr
    g = src("server/generation.py")
    assert "PriorityRequestQueue(enabled=priority_enabled())" in g
    # the decode-protection override only runs when priority scheduling is on
    i = g.index("if priority_enabled():")
    assert "batch_gen.protect_decode" in g[i:i + 2500]
    ar = src("generate/ar.py")
    assert "if _priority_enabled():" in ar and 'getattr(self, "protect_decode", True)' in ar


def test_every_endpoint_gets_its_class_from_one_place():
    rn = src("server/request_normalization.py")
    # one place covers chat/completions, responses and anthropic; the stream flag is now only the unlabelled fallback
    assert "interactive=_interactive" in rn and 'bool(getattr(request, "stream", False))' in rn


def test_background_cap_never_applies_without_a_reserve():
    g = src("server/generation.py")
    assert "bg_capacity = None" in g and "if _reserve > 0 and max_num_seqs is not None and max_num_seqs > 1:" in g


def test_background_rows_never_store_apc_snapshots_and_are_gated():
    g = src("server/generation.py")
    assert 'gen_kwargs["_apc_background"] = True' in g and "priority_enabled() and not args.interactive and not stores_snapshots(args)" in g
    ar = src("generate/ar.py")
    assert '"_apc_background",' in ar                                  # stripped from model kwargs
    assert ar.count('"no_store": bool(') == 2                           # warm/mixed and cold meta builders
    assert 'if meta.get("no_store"):' in ar                             # end-of-prefill commit is skipped
    pr = src("generate/priority.py")
    assert 'os.environ.get("MLX_VLM_APC_BG_STORE", "")' in pr           # default: background does not store


def test_checkpoints_per_request_cap_is_off_by_default():
    c = src("apc_coordinator.py")
    assert 'os.environ.get("MLX_VLM_APC_CHECKPOINTS_PER_REQUEST", "0")' in c and "if _cap > 0:" in c
    assert "\nimport os\n" in c


def test_short_job_and_disconnect_knobs_are_off_by_default():
    pr = src("generate/priority.py")
    assert 'os.environ.get("MLX_VLM_SMALL_PROMPT_TOKENS"' in pr or '"MLX_VLM_SMALL_PROMPT_TOKENS", 0' in pr
    assert 'os.environ.get("MLX_VLM_CANCEL_ON_DISCONNECT", "")' in pr
    oa = src("server/openai.py")
    assert "CancelToken() if cancel_on_disconnect() else None" in oa     # no token, no watcher, stock path, unless enabled
    assert "gen_args.cancel_token = _cancel_token" in oa and "async def _run_cancellable" in oa
    g = src("server/generation.py")
    assert "cancel_on_disconnect() and is_cancelled(item)" in g and "max_rank=rank" in g


def test_short_reserve_is_off_by_default_and_long_jobs_keep_a_slot():
    pr = src("generate/priority.py")
    assert '_env_int("MLX_VLM_SHORT_RESERVE", 0)' in pr
    g = src("server/generation.py")
    assert "long_capacity = None" in g and "_long_total = max(1, _bg_total - _sr)" in g
    assert '"short": is_short_job(request)' in g


def test_protect_short_is_off_by_default_and_only_extends_the_protect_rule():
    pr = src("generate/priority.py")
    assert 'os.environ.get("MLX_VLM_PROTECT_SHORT", "")' in pr
    g = src("server/generation.py")
    assert "_protect_short = protect_short()" in g
    assert "_protect_short" in g and 'info.get("short", False)' in g and "< _short_cap" in g   # bounded by tokens generated
    assert '_env_int("MLX_VLM_PROTECT_SHORT_MAX_TOKENS", 600)' in pr


def test_explicit_class_header_is_wired_end_to_end_and_unlabelled_keeps_the_stream_rule():
    pr = src("generate/priority.py")
    assert 'CLASS_HEADER = b"x-mlx-class"' in pr and "class RequestClassMiddleware" in pr
    assert '_env_int' not in pr.split("def unlabeled_class")[1].split("def resolve_request_class")[0]
    rn = src("server/request_normalization.py")
    assert "resolve_request_class(REQUEST_CLASS.get()" in rn and "request_class=_class_label" in rn
    assert "interactive=_interactive" in rn and 'getattr(request, "stream", False)' in rn      # the old rule is still the fallback
    assert "app.add_middleware(RequestClassMiddleware)" in src("server/app.py")
    g = src("server/generation.py")
    assert "request_class: str" in g and "class_name(args)" in g and "class_name(request.args)" in g


def test_labelled_background_loops_can_keep_their_prefix_and_it_is_off_by_default():
    g = src("server/generation.py")
    assert "not stores_snapshots(args)" in g and "_apc_bgloop" not in g
    pr = src("generate/priority.py")
    assert 'os.environ.get("MLX_VLM_BG_LABEL_STORE", "")' in pr and "def stores_snapshots" in pr      # unset = stock
    assert '(getattr(args, "request_class", "") or "") == "background"' in pr                          # only an explicit label qualifies



def test_background_entry_quota_is_wired_from_request_to_eviction_and_off_by_default():
    g = src("server/generation.py")
    assert 'gen_kwargs["_apc_bglabel"] = True' in g and "is_bg_entry(args)" in g
    ar = src("generate/ar.py")
    assert '"_apc_bglabel",' in ar and ar.count('"bg_entry": bool(') == 2 and ar.count('background=bool(meta.get("bg_entry"))') == 2
    ap = src("apc.py")
    assert "background: bool = False" in ap and "self._exact_trim(key)" in ap and "self._exact_pressure_victim()" in ap
    assert "if bg_max <= 0 or entry is None:" in ap                         # quota unset: the original popitem loop
    pr = src("generate/priority.py")
    assert 'return max(0, _env_int("MLX_VLM_BG_ENTRY_MAX", 0))' in pr
    assert "background=background" in src("apc_coordinator.py")


def test_default_tool_parser_applies_only_when_nothing_can_be_inferred_and_is_off_by_default():
    r = src("tools/registry.py")
    assert 'os.environ.get("MLX_VLM_TOOL_PARSER_DEFAULT", "")' in r
    body = r.split("def _infer_tool_parser_from_processor")[1].split("def load_tool_module")[0]
    assert "if inferred is None:" in body and "if fallback:" in body            # only a miss falls back; unset env = the old None
    assert "override: Optional[str] = None" in body and body.index("if override is not None") < body.index("MLX_VLM_TOOL_PARSER_DEFAULT")   # a request's own parser still wins


def test_default_tool_parser_behaviour_without_importing_mlx():
    import importlib.util, os, sys, types
    spec = importlib.util.spec_from_file_location("reg_under_test", str(ROOT / "tools/registry.py"))
    pkg = types.ModuleType("mlx_vlm.tools"); pkg.__path__ = []
    sys.modules.setdefault("mlx_vlm", types.ModuleType("mlx_vlm")); sys.modules["mlx_vlm.tools"] = pkg
    mod = importlib.util.module_from_spec(spec); sys.modules["reg_under_test"] = mod; spec.loader.exec_module(mod)
    proc = types.SimpleNamespace(tokenizer=types.SimpleNamespace(chat_template=None))          # Qwen4: template string unset
    os.environ.pop("MLX_VLM_TOOL_PARSER_DEFAULT", None)
    assert mod._infer_tool_parser_from_processor(proc) is None                                   # stock behaviour
    os.environ["MLX_VLM_TOOL_PARSER_DEFAULT"] = "qwen3_coder"
    try:
        assert mod._infer_tool_parser_from_processor(proc) == "qwen3_coder"
        assert mod._infer_tool_parser_from_processor(proc, override="mistral") == "mistral"     # a request override wins
        has = types.SimpleNamespace(tokenizer=types.SimpleNamespace(chat_template="<|tool_calls_section_begin|>"))
        assert mod._infer_tool_parser_from_processor(has) == "kimi_k2"                           # an inferable template is never overridden
        os.environ["MLX_VLM_TOOL_PARSER_DEFAULT"] = "not-a-parser"
        try:
            mod._infer_tool_parser_from_processor(proc); raise AssertionError("bad name must fail loudly")
        except ValueError:
            pass
    finally:
        os.environ.pop("MLX_VLM_TOOL_PARSER_DEFAULT", None)


def test_effort_aliases_are_wired_where_the_effort_is_read_and_off_by_default():
    rn = src("server/request_normalization.py")
    assert "alias_reasoning_effort(normalized)" in rn and "normalized not in _DISABLED_REASONING_EFFORTS" in rn   # disabled-ness is judged on the raw value
    pr = src("generate/priority.py")
    assert 'os.environ.get("MLX_VLM_EFFORT_ALIASES", "")' in pr and "if effort is None or not effort_aliases_enabled():" in pr


def test_admission_cap_is_wired_inside_the_class_middleware_and_off_by_default():
    app = src("server/app.py")
    assert "from ..generate.priority import AdmissionMiddleware, RequestClassMiddleware" in app
    # add_middleware order: the one added LAST is outermost. Admission must be added BEFORE the class middleware, so REQUEST_CLASS is set when it runs.
    assert app.index("app.add_middleware(AdmissionMiddleware)") < app.index("app.add_middleware(RequestClassMiddleware)")
    pr = src("generate/priority.py")
    assert '_env_int("MLX_VLM_ADMISSION_MAX_INFLIGHT", 0)' in pr                                   # default 0 = off
    assert "if cap <= 0 or scope.get(\"type\") != \"http\" or not is_generation_request(scope):" in pr  # off = pass straight through, not even counted
    assert 'label in ("normal", "background")' in pr                                               # interactive and unlabelled are never refused
