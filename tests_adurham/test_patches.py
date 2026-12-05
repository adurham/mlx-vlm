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
    block = s[s.index("MLX_VLM_DECODE_PER_PREFILL"):][:900]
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
