import csv
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from compare import build_comparison, load_runs, plot_curves
from eval import scorer, scorer_e
from kv_compression.token_drop.methods.dynamic_v11 import DynamicKVClusterV11
from kv_compression.token_drop.telemetry import trace_selection
from perf import CacheLayer, PerfCollector, atomic_jsonl, cache_snapshot, continuation_tokens, phase_memory, start_phase


def write_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


def prediction(sample, text, length=4096):
    return {"_id": sample, "pred": text, "answers": ["yes", "y"], "all_classes": None, "length": length}


def performance(sample, size, slots=10, repeat=0, input_length=4096, workload="longbench"):
    return {
        "_id": sample, "workload": workload, "repeat": repeat, "input_tokens": input_length,
        "decode_steps": 128, "prompt_sha256": "prompt", "continuation_sha256": "continuation",
        "prefill_cache": {"storage_bytes": size, "layers": [{"logical_slots": slots}]},
        "decode_cache": {"storage_bytes": size * 2}, "prefill_ms": 4.0, "ttft_ms": 5.0,
        "decode_ms_per_token": 2.0, "decode_tokens_per_s": 500.0,
    }


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.raw = self.root / "qwen2_dynamickv_v11_512_8_7_maxpool"
        self.grouped = self.root / "qwen2_grouped_test_512_8_7_maxpool"

    def test_legacy_scoring_multiple_methods_and_missing_ids(self):
        raw = [prediction("a", "yes"), prediction("b", "no")]
        alternative = [prediction("a", "no"), prediction(None, "yes"), prediction("c", "yes")]
        del alternative[1]["_id"]
        write_rows(self.raw / "qasper" / "dynamickv_v11.json", raw)
        write_rows(self.raw / "qasper" / "fullkv.json", alternative)
        metrics = self.raw / "qasper" / "metrics.json"
        metrics.write_text('{\n  "qasper": 50\n}', encoding="utf-8")
        old_csv = self.raw / "results.csv"
        old_csv.write_bytes(b"dataset,qasper\r\ndynamickv_v11,50\r\n")

        command = [sys.executable, "-B", str(Path(__file__).with_name("compare.py")),
                   "--results_dir", str(self.raw), "--bootstrap_count", "10"]
        subprocess.run(command, check=True, capture_output=True, text=True)
        with (self.raw / "comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        raw_score = next(row for row in rows if row["kind"] == "quality" and row["method"] == "dynamickv_v11")
        self.assertEqual(float(raw_score["score"]), scorer("qasper", ["yes", "no"], [["yes", "y"]] * 2, None))
        self.assertEqual(raw_score["prefill_storage_mib_mean"], "")
        pair = next(row for row in rows if row["kind"] == "quality_pair" and row["method"] == "fullkv")
        self.assertEqual(float(pair["paired_delta"]), -100)
        self.assertEqual(float(pair["paired_coverage"]), 1 / 3)
        self.assertFalse(any(row["kind"] == "performance" for row in rows))
        self.assertEqual(metrics.read_text(encoding="utf-8"), '{\n  "qasper": 50\n}')
        self.assertEqual(old_csv.read_bytes(), b"dataset,qasper\r\ndynamickv_v11,50\r\n")

    def test_sidecars_equal_bytes_equal_length_and_curve(self):
        for directory, method, size, answer in ((self.raw, "dynamickv_v11", 1024**2, "no"),
                                                  (self.grouped, "grouped_test", 1048576 * 1.02, "yes")):
            write_rows(directory / "qasper" / f"{method}.json", [prediction("a", answer)])
            rows = [performance("a", int(size)), performance("a", int(size), repeat=1)]
            write_rows(directory / "qasper" / f"{method}.perf.jsonl", rows)
            write_rows(directory / "unscored" / f"{method}.perf.jsonl", [performance("b", 100, workload="fixed")])
        runs = load_runs(self.raw) + load_runs(self.grouped)
        rows = build_comparison(runs, {"dynamickv_v11"}, 10, 42)
        pairs = [row for row in rows if row["kind"] == "performance_pair" and row["bucket"] == "all"]
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["prefill_within_5pct_bytes_n"], 1)
        self.assertEqual(pairs[0]["same_layer_lengths_n"], 1)
        self.assertAlmostEqual(pairs[0]["prefill_cache_saved_pct_mean"], -2, places=3)
        for kind in ("equal_bytes_quality_pair", "equal_length_quality_pair"):
            pair = next(row for row in rows if row["kind"] == kind)
            self.assertEqual(pair["paired_delta"], 100)
        perf = next(row for row in rows if row["kind"] == "performance" and row["dataset"] == "unscored")
        self.assertEqual(perf["decode_tokens_per_s_p50"], 500)
        self.assertEqual(perf["workload"], "fixed")
        self.assertEqual(len([row for row in rows if row["kind"] == "quality_cache_curve"]), 2)
        try:
            import matplotlib
        except ImportError:
            pass
        else:
            plot = self.root / "comparison.svg"
            self.assertTrue(plot_curves(rows, plot))
            self.assertIn("Measured prefill KV cache", plot.read_text(encoding="utf-8"))

    def test_longbench_e_and_duplicate_ids(self):
        records = [prediction("a", "yes", 3999), prediction("b", "no", 4000), prediction("c", "yes", 8000)]
        path = self.raw / "qasper_e" / "dynamickv_v11.json"
        write_rows(path, records)
        rows = build_comparison(load_runs(self.raw), set(), 10, 42)
        buckets = {row["bucket"]: row["score"] for row in rows if row["kind"] == "quality" and row["bucket"] != "all"}
        self.assertEqual(buckets, scorer_e("qasper", [row["pred"] for row in records],
                                          [row["answers"] for row in records], [3999, 4000, 8000], None))
        self.assertTrue(all(row["split"] == "longbench-e" for row in rows))
        write_rows(path, [records[0], records[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate _id"):
            load_runs(self.raw)

    def test_incomplete_measurement_keeps_existing_sidecar(self):
        sidecar = self.root / "dynamickv_v11.perf.jsonl"
        sidecar.write_text("old\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            with atomic_jsonl(sidecar) as stream:
                stream.write("partial\n")
                raise RuntimeError("simulated inference failure")
        self.assertEqual(sidecar.read_text(encoding="utf-8"), "old\n")
        self.assertEqual(list(self.root.iterdir()), [sidecar])


class CacheMetricsTest(unittest.TestCase):
    def test_storage_alias_and_known_gqa_byte_ratio(self):
        key = torch.empty((1, 4, 32, 128), dtype=torch.bfloat16)
        view = key[:, :, :8, :]
        snapshot = cache_snapshot(((view, view),))
        self.assertEqual(snapshot["payload_bytes"], 2 * view.numel() * 2)
        self.assertEqual(snapshot["storage_bytes"], key.numel() * 2)
        for heads in (4, 28):
            key = torch.empty((1, heads, 8, 128), dtype=torch.bfloat16)
            snapshot = cache_snapshot(((key, torch.empty_like(key)),))
            self.assertEqual(snapshot["storage_bytes"], 2 * heads * 8 * 128 * 2)
        self.assertIn("unavailable_reason", cache_snapshot(object()))

    def test_packed_layout_hook(self):
        key = torch.empty(5, 16, dtype=torch.bfloat16)
        value = torch.empty_like(key)
        positions = torch.empty(7, dtype=torch.int32)
        tail = torch.empty(2, 16, dtype=torch.bfloat16)
        layer = CacheLayer(key, value, 2, 7, metadata=(positions,), tail=(tail, key), group_unique_positions=(2, 3))
        cache = SimpleNamespace(iter_kv_cache_metrics=lambda: iter([layer]))
        snapshot = cache_snapshot(cache)
        self.assertEqual(snapshot["metadata_storage_bytes"], 28)
        self.assertEqual(snapshot["tail_storage_bytes"], 64)
        self.assertEqual(snapshot["storage_bytes"], 2 * 5 * 16 * 2 + 28 + 64)
        self.assertEqual(snapshot["layers"][0]["group_unique_positions"], [2, 3])

    def test_fixed_decode_positions_and_cache_growth(self):
        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.positions = []
                self.tokens = []

            def forward(self, input_ids, position_ids, past_key_values, use_cache, return_dict, cache_position):
                self.positions.append(position_ids.flatten().tolist())
                self.tokens.append(input_ids.flatten().tolist())
                if not position_ids.flatten().equal(cache_position):
                    raise AssertionError("RoPE and cache positions must agree")
                key = input_ids.reshape(1, 1, -1, 1).float()
                if past_key_values:
                    key = torch.cat((past_key_values[0][0], key), dim=2)
                else:
                    key = key[:, :, -2:, :].contiguous().clone()
                return SimpleNamespace(logits=torch.zeros((1, 1, 2)), past_key_values=((key, key.clone()),))

        model = FakeModel()
        ids = torch.tensor([[3, 4, 5, 6]])
        continuation = continuation_tokens(ids, 3)
        result = PerfCollector(model, 3).measure(ids, continuation)
        self.assertEqual(model.positions, [[0, 1, 2, 3], [4], [5], [6]])
        self.assertEqual(model.tokens, [[3, 4, 5, 6], [4], [5], [6]])
        self.assertEqual(result["prefill_cache"]["storage_bytes"], 16)
        self.assertEqual(result["decode_cache"]["storage_bytes"], 40)
        self.assertAlmostEqual(result["decode_ms_per_token"] * result["decode_tokens_per_s"], 1000)
        self.assertGreaterEqual(result["ttft_ms"], result["prefill_ms"])

    def test_cuda_phase_counters_report_increment_from_start(self):
        device = torch.device("cuda:0")
        with (patch.object(torch.cuda, "synchronize") as sync,
              patch.object(torch.cuda, "memory_allocated", return_value=100),
              patch.object(torch.cuda, "reset_peak_memory_stats") as reset,
              patch.object(torch.cuda, "max_memory_allocated", return_value=140)):
            _, start_bytes = start_phase(device)
            result = phase_memory(device, start_bytes)
        sync.assert_called_once_with(device)
        reset.assert_called_once_with(device)
        self.assertEqual(result, {"start_allocated_bytes": 100, "peak_allocated_bytes": 140, "peak_increment_bytes": 40})

    def test_original_reallocation_traces_final_positions(self):
        torch.manual_seed(7)
        length = 20
        tokens = torch.arange(length).reshape(1, 1, length, 1).float().expand(1, 4, length, 2)
        scores = []
        keys = []
        values = []
        with trace_selection(2) as trace:
            for layer in range(4):
                cluster = DynamicKVClusterV11(4, 4, 7, 3, layer_idx=layer)
                score, _, key, value = cluster.budget_compute_per_layer(tokens, torch.randn_like(tokens), tokens, None)
                scores.append(score)
                keys.append(key)
                values.append(value)
            keys, _, _ = cluster.update_and_reset_budget(keys, values, [], scores)
        for layer, key in enumerate(keys):
            self.assertTrue(torch.equal(trace.layers[layer][1], key[..., 0].long()))
        summaries = trace.summarize()
        self.assertEqual([row["recent_window_tokens"] for row in summaries], [4] * 4)
        self.assertEqual(len(summaries[0]["groups"]), 2)


if __name__ == "__main__":
    unittest.main()
