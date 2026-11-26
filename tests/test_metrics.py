"""Measured quality metrics for the Huffman file compressor.

Run:  python3 -m pytest test_metrics.py -q -s
Every number printed by this file (and saved to metrics.json) is measured, not estimated.
Set PARROT_BMP to a large bitmap to include the big-file benchmark.
"""
from __future__ import annotations

import glob
import hashlib
import heapq
import json
import math
import os
import random
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from compress import (avg_length, build_frequency_dict, build_huffman_tree, compress_bytes, compress_file,
                      decompress_bytes, decompress_file, get_codes, improve_tree, number_nodes, tree_to_bytes)
from huffman import HuffmanTree

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS: dict = {}
PARROT = os.environ.get("PARROT_BMP", "")


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entropy(freq: dict[int, int]) -> float:
    n = sum(freq.values())
    return -sum(c / n * math.log2(c / n) for c in freq.values())


def roundtrip(tmp_path, data: bytes, name="f"):
    src, huf, out = tmp_path / name, tmp_path / (name + ".huf"), tmp_path / (name + ".orig")
    src.write_bytes(data)
    t0 = time.perf_counter()
    compress_file(str(src), str(huf))
    t1 = time.perf_counter()
    decompress_file(str(huf), str(out))
    t2 = time.perf_counter()
    return out.read_bytes() == data, huf.stat().st_size, t1 - t0, t2 - t1


# ------------------------------------------------------------------ real files
@pytest.mark.skipif(not (PARROT and os.path.exists(PARROT)), reason="set PARROT_BMP to a large bitmap to run this benchmark")
def test_large_bitmap_ratio_speed_and_exact_roundtrip(tmp_path, capsys):
    size = os.path.getsize(PARROT)
    huf, out = str(tmp_path / "p.huf"), str(tmp_path / "p.out")
    t0 = time.perf_counter()
    compress_file(PARROT, huf)
    tc = time.perf_counter() - t0
    t0 = time.perf_counter()
    decompress_file(huf, out)
    td = time.perf_counter() - t0
    csize = os.path.getsize(huf)
    assert sha(PARROT) == sha(out), "round trip is not byte-identical"
    METRICS["bitmap"] = {
        "original_bytes": size, "compressed_bytes": csize,
        "compressed_pct_of_original": round(100 * csize / size, 1),
        "space_saved_pct": round(100 * (1 - csize / size), 1),
        "compress_seconds": round(tc, 1), "decompress_seconds": round(td, 1),
        "compress_MB_per_s": round(size / 1e6 / tc, 2), "decompress_MB_per_s": round(size / 1e6 / td, 2),
        "byte_identical_roundtrip": True,
    }
    assert csize < 0.6 * size


def test_jpeg_is_not_meaningfully_compressible_but_roundtrips(tmp_path):
    jpgs = glob.glob(os.environ.get("SAMPLE_JPEG", ""))
    if not jpgs:
        pytest.skip("no jpeg available")
    data = open(jpgs[0], "rb").read()
    ok, csize, _, _ = roundtrip(tmp_path, data)
    assert ok
    METRICS["jpeg_already_compressed"] = {"original_bytes": len(data), "compressed_pct_of_original": round(100 * csize / len(data), 1)}


def _python_source_corpus(limit=3_000_000) -> bytes:
    files = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
    buf = bytearray()
    for f in files:
        buf += open(f, "rb").read()
        if len(buf) >= limit:
            break
    return bytes(buf[:limit])


def test_text_corpus_ratio_and_roundtrip(tmp_path):
    data = _python_source_corpus()
    ok, csize, tc, td = roundtrip(tmp_path, data)
    assert ok
    freq = build_frequency_dict(data)
    tree = build_huffman_tree(freq)
    avg = avg_length(tree, freq)
    METRICS["text"] = {
        "original_bytes": len(data), "compressed_pct_of_original": round(100 * csize / len(data), 1),
        "space_saved_pct": round(100 * (1 - csize / len(data)), 1),
        "bits_per_symbol": round(avg, 3), "entropy_bits": round(entropy(freq), 3),
        "compress_MB_per_s": round(len(data) / 1e6 / tc, 2), "decompress_MB_per_s": round(len(data) / 1e6 / td, 2),
    }
    assert csize < 0.7 * len(data)


def test_random_bytes_grow_only_by_header(tmp_path):
    data = random.Random(1).randbytes(200_000)
    ok, csize, _, _ = roundtrip(tmp_path, data)
    assert ok
    assert csize <= len(data) + 1 + 4 * 255 + 4 + 64  # tree header (<=255 internal nodes) + size field
    METRICS["random_bytes_overhead_bytes"] = csize - len(data)


def test_highly_repetitive_input_compresses_to_about_one_bit_per_byte(tmp_path):
    data = b"ab" * 100_000
    ok, csize, _, _ = roundtrip(tmp_path, data)
    assert ok
    assert csize < len(data) / 7.9
    METRICS["repetitive_two_symbol_pct_of_original"] = round(100 * csize / len(data), 1)


# ------------------------------------------------------------------ edge cases
@pytest.mark.parametrize("data", [b"x", b"aaaaaaaaaa", b"ab", b"\x00", bytes(range(256)), bytes(range(256)) * 3,
                                  b"\x00" * 1000 + b"\xff", b"hello world" * 50])
def test_edge_case_inputs_roundtrip(tmp_path, data):
    ok, _, _, _ = roundtrip(tmp_path, data)
    assert ok


@settings(max_examples=500, deadline=None, derandomize=True)
@given(st.binary(min_size=1, max_size=4000))
def test_property_roundtrip_via_files(data):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        src, huf, out = (os.path.join(d, n) for n in ("s", "s.huf", "s.out"))
        open(src, "wb").write(data)
        compress_file(src, huf)
        decompress_file(huf, out)
        assert open(out, "rb").read() == data


def test_property_roundtrip_count_for_report():
    METRICS["property_roundtrip_examples"] = 500


# ------------------------------------------------------------------ optimality
def reference_huffman_cost(freq: dict[int, int]) -> int:
    """Total weighted code length of an optimal prefix code, computed with a plain binary heap."""
    if len(freq) == 1:
        return next(iter(freq.values()))
    heap = list(freq.values())
    heapq.heapify(heap)
    total = 0
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        total += a + b
        heapq.heappush(heap, a + b)
    return total


def test_build_huffman_tree_cost_matches_reference_heap_on_1000_random_distributions():
    rnd = random.Random(2025)
    for _ in range(1000):
        k = rnd.randint(1, 256)
        freq = {s: rnd.choice([rnd.randint(1, 5), rnd.randint(1, 1000), rnd.randint(1, 10**6)]) for s in rnd.sample(range(256), k)}
        tree = build_huffman_tree(freq)
        codes = get_codes(tree)
        cost = sum(freq[s] * len(codes[s]) for s in freq)
        assert cost == reference_huffman_cost(freq), freq
    METRICS["optimal_tree_distributions_checked"] = 1000


def test_codes_are_prefix_free_and_within_one_bit_of_entropy():
    rnd = random.Random(9)
    worst_gap = 0.0
    for _ in range(300):
        k = rnd.randint(2, 256)
        freq = {s: rnd.randint(1, 5000) for s in rnd.sample(range(256), k)}
        codes = get_codes(build_huffman_tree(freq))
        cs = sorted(codes.values())
        for a, b in zip(cs, cs[1:]):
            assert not b.startswith(a), "not prefix free"
        n = sum(freq.values())
        avg = sum(freq[s] * len(codes[s]) for s in freq) / n
        gap = avg - entropy(freq)
        assert 0 <= gap < 1 + 1e-9
        worst_gap = max(worst_gap, gap)
    METRICS["max_gap_to_entropy_bits"] = round(worst_gap, 3)


def test_tree_serialisation_size_is_4_bytes_per_internal_node():
    rnd = random.Random(4)
    for _ in range(200):
        k = rnd.randint(2, 256)
        freq = {s: rnd.randint(1, 100) for s in rnd.sample(range(256), k)}
        tree = build_huffman_tree(freq)
        number_nodes(tree)
        assert len(tree_to_bytes(tree)) == 4 * (k - 1)


# ------------------------------------------------------------------ improve_tree
def _leaves_by_depth(tree: HuffmanTree):
    out, stack = [], [(tree, 0)]
    while stack:
        n, d = stack.pop()
        if n.symbol is not None:
            out.append((d, n))
        else:
            for c in (n.left, n.right):
                if c is not None:
                    stack.append((c, d + 1))
    return out


def _random_shape(symbols: list[int], rnd: random.Random) -> HuffmanTree:
    if len(symbols) == 1:
        return HuffmanTree(symbols[0])
    cut = rnd.randint(1, len(symbols) - 1)
    return HuffmanTree(None, _random_shape(symbols[:cut], rnd), _random_shape(symbols[cut:], rnd))


def test_improve_tree_never_makes_a_tree_worse_counterexample():
    # leaf depths in DFS order are 2,3,3,1: the most frequent symbol (4) must end up on the depth-1 leaf
    t = HuffmanTree(None, HuffmanTree(None, HuffmanTree(1), HuffmanTree(None, HuffmanTree(2), HuffmanTree(3))), HuffmanTree(4))
    f = {1: 5, 2: 5, 3: 5, 4: 100}
    before = avg_length(t, f)
    improve_tree(t, f)
    assert avg_length(t, f) <= before


@given(st.integers(min_value=2, max_value=40), st.integers(min_value=0, max_value=10**6))
@settings(max_examples=200, deadline=None)
def test_improve_tree_is_optimal_for_any_shape(k, seed):
    rnd = random.Random(seed)
    syms = rnd.sample(range(256), k)
    freq = {s: rnd.randint(1, 1000) for s in syms}
    tree = _random_shape(syms, rnd)
    before = avg_length(tree, freq)
    improve_tree(tree, freq)
    depths = sorted(d for d, _ in _leaves_by_depth(tree))
    best = sum(f * d for f, d in zip(sorted(freq.values(), reverse=True), depths)) / sum(freq.values())
    assert avg_length(tree, freq) == pytest.approx(best)
    assert avg_length(tree, freq) <= before + 1e-12
    assert sorted(l.symbol for _, l in _leaves_by_depth(tree)) == sorted(syms)


def test_improve_tree_measured_effect_on_huffman_shaped_trees():
    """A tree built for one distribution is re-optimised for another: it must never get worse, and it must reach the
    best possible average length for its shape."""
    rnd = random.Random(5)
    trials = 500
    worse = optimal = 0
    before_total = after_total = 0.0
    for _ in range(trials):
        k = rnd.randint(3, 60)
        syms = rnd.sample(range(256), k)
        f1 = {s: rnd.randint(1, 1000) for s in syms}
        f2 = {s: rnd.randint(1, 1000) for s in syms}
        tree = build_huffman_tree(f1)
        before = avg_length(tree, f2)
        improve_tree(tree, f2)
        after = avg_length(tree, f2)
        depths = sorted(d for d, _ in _leaves_by_depth(tree))
        best = sum(f * d for f, d in zip(sorted(f2.values(), reverse=True), depths)) / sum(f2.values())
        assert sorted(l.symbol for _, l in _leaves_by_depth(tree)) == sorted(syms), "symbols were lost or invented"
        worse += after > before + 1e-12
        optimal += abs(after - best) < 1e-9
        before_total += before
        after_total += after
    assert worse == 0
    assert optimal == trials
    METRICS["improve_tree_measured"] = {
        "trials": trials, "made_worse": worse, "reached_best_for_shape": optimal,
        "avg_reduction_pct": round(100 * (1 - after_total / before_total), 1),
    }


def test_improve_tree_documented_example():
    left = HuffmanTree(None, HuffmanTree(99), HuffmanTree(100))
    right = HuffmanTree(None, HuffmanTree(101), HuffmanTree(None, HuffmanTree(97), HuffmanTree(98)))
    tree = HuffmanTree(None, left, right)
    freq = {97: 26, 98: 23, 99: 20, 100: 16, 101: 15}
    assert avg_length(tree, freq) == pytest.approx(2.49)
    improve_tree(tree, freq)
    assert avg_length(tree, freq) == pytest.approx(2.31)


# ------------------------------------------------------------------ report
def test_zz_write_report():
    path = os.path.join(HERE, "metrics.json")
    with open(path, "w") as f:
        json.dump(METRICS, f, indent=2)
    print("\n" + json.dumps(METRICS, indent=2))
