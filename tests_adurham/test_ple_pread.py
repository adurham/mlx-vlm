"""Unit tests for the pread path of mlx_vlm/models/qwen4_exp/ple_storage.py (read_threads > 1). Needs mlx and numpy only: the module is loaded by path.
Run: python -m pytest tests_adurham/test_ple_pread.py -q   (or: python tests_adurham/test_ple_pread.py)

What they prove: with read_threads set, the external n-gram (PLE) table returns the same rows as a plain mx.dequantize of the checkpoint's own tensors for every
supported bit width, the same as the stock mmap path, with the same cache statistics; the switch is off by default and follows kwarg > manifest key >
PLE_READ_THREADS; one file descriptor per shard FILE (the stock path opens one mmap per tensor per shard, ~460 on the real checkpoint against a 256 soft limit);
a truncated file fails loudly instead of returning garbage."""
import importlib.util
import json
import os
import pathlib
import sys
import tempfile

import mlx.core as mx
import numpy as np

_p = pathlib.Path(__file__).resolve().parents[1] / "mlx_vlm" / "models" / "qwen4_exp" / "ple_storage.py"
_spec = importlib.util.spec_from_file_location("adurham_ple_storage", _p)
assert _spec is not None and _spec.loader is not None
S = importlib.util.module_from_spec(_spec)
sys.modules["adurham_ple_storage"] = S  # the module's dataclass looks itself up here
_spec.loader.exec_module(S)

PREFIX = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards"


def write_checkpoint(path, shard_rows, quantization, width=160):
    """A synthetic Qwen4-Exp checkpoint: one n-gram shard tensor triple per entry of shard_rows; returns the resident dequantized table."""
    path.mkdir()
    tensors = {"language_model.model.embed_tokens.weight": mx.zeros((4, 8))}
    config = {"text_config": {}, "quantization": {}}
    resident = []
    for shard, rows in enumerate(shard_rows):
        prefix = f"{PREFIX}.{shard}"
        table = mx.random.normal((rows, width), dtype=mx.bfloat16, key=mx.random.key(shard))
        params = mx.quantize(table, **quantization)
        for name, tensor in zip(("weight", "scales", "biases"), params):
            tensors[f"{prefix}.{name}"] = tensor
        config["quantization"][prefix] = quantization
        resident.append(mx.dequantize(*params, **quantization))
    mx.save_safetensors(str(path / "model.safetensors"), tensors)
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: "model.safetensors" for key in tensors}}))
    (path / "config.json").write_text(json.dumps(config))
    return mx.concatenate(resident)


def make_view(tmp, bits=6, shard_rows=(5, 11)):
    quantization = {"bits": bits, "group_size": 32, "mode": "affine"}
    resident = write_checkpoint(tmp / "source", shard_rows, quantization)
    S.prepare_external_ple_model(tmp / "source", tmp / "view")
    return resident, tmp / "view" / "ple-store.json"


def test_pread_matches_resident_dequantization_and_the_stock_path_for_every_bit_width():
    for bits in (1, 2, 3, 4, 5, 6, 8):
        for read_threads in (2, 8):
            with tempfile.TemporaryDirectory() as d:
                resident, manifest = make_view(pathlib.Path(d), bits)
                store = S.QuantizedMMapNGramEmbedding(manifest, cache_rows=8, read_threads=read_threads)
                stock = S.QuantizedMMapNGramEmbedding(manifest, cache_rows=0, read_threads=0)
                assert store.read_threads == read_threads and store._shards == [] and store._pread is not None
                assert stock._pread is None and len(stock._shards) == 2
                row_bytes = 160 * bits // 8 + 2 * 5 * 2
                ids = np.array([[15, 4, 5, 4], [0, 10, 15, 7]])  # rows 4 and 5 straddle the shard boundary; repeats hit the cache
                expected = np.asarray(resident.astype(mx.float32))[ids]
                for _ in range(2):
                    got = store(ids)
                    mx.eval(got)
                    np.testing.assert_array_equal(np.asarray(got.astype(mx.float32)), expected, err_msg=f"bits={bits} threads={read_threads}")
                np.testing.assert_array_equal(np.asarray(stock(ids).astype(mx.float32)), expected)
                assert store.stats.cache_misses == 6, (bits, read_threads, store.stats)
                assert store.stats.bytes_read == 6 * row_bytes, (bits, read_threads, store.stats)


def test_pread_switch_is_off_by_default_and_precedence_is_kwarg_then_manifest_then_environment():
    saved = os.environ.pop("PLE_READ_THREADS", None)
    try:
        with tempfile.TemporaryDirectory() as d:
            _, manifest = make_view(pathlib.Path(d))
            off = S.QuantizedMMapNGramEmbedding(manifest)
            assert off.read_threads == 0 and off._pread is None and len(off._shards) == 2
            os.environ["PLE_READ_THREADS"] = "4"
            env = S.QuantizedMMapNGramEmbedding(manifest)
            assert env.read_threads == 4 and env._pread is not None
            data = json.loads(manifest.read_text())
            data["read_threads"] = 3
            manifest.write_text(json.dumps(data))
            assert S.QuantizedMMapNGramEmbedding(manifest).read_threads == 3  # the manifest key beats the environment
            assert S.QuantizedMMapNGramEmbedding(manifest, read_threads=0).read_threads == 0  # an explicit argument beats both
            assert S.QuantizedMMapNGramEmbedding(manifest, read_threads=0)._pread is None
    finally:
        os.environ.pop("PLE_READ_THREADS", None)
        if saved is not None:
            os.environ["PLE_READ_THREADS"] = saved


def test_pread_uses_one_descriptor_per_file_and_a_truncated_file_fails_loudly():
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        resident, manifest = make_view(tmp, bits=6, shard_rows=(7, 9, 12))
        store = S.QuantizedMMapNGramEmbedding(manifest, read_threads=4)
        assert len(set(store._pread["fds"].ravel().tolist())) == 1  # three shards x three tensors, one file, one descriptor (the stock path: nine mmaps)
        assert store._read_row(10)[0].shape == (160 * 6 // 32,)
        got = store(np.array([27, 0, 8]))
        np.testing.assert_array_equal(np.asarray(got.astype(mx.float32)), np.asarray(resident.astype(mx.float32))[[27, 0, 8]])
        empty = store(np.zeros((0,), dtype=np.int64))
        assert empty.shape == (0, 160)
        try:
            store(np.array([28]))
            raise AssertionError("an out-of-range row id must raise")
        except IndexError:
            pass
        target = (tmp / "source" / "model.safetensors").resolve()
        os.truncate(target, 200)  # the descriptors stay valid; every read beyond the header now comes back short
        try:
            store(np.array([1, 2, 3, 20]))
            raise AssertionError("a short read must raise")
        except OSError as e:
            assert "short read" in str(e)


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)):
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print("ALL PASS" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
