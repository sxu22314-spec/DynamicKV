from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kv_compression.token_drop.methods.dynamic_v11 import DynamicKVClusterV11
from kv_compression.token_drop.telemetry import trace_selection
from perf import PerfCollector, cache_snapshot, clear_request_state

if find_spec("transformers") is None:
    raise unittest.SkipTest("Qwen2 tests require the repository's Transformers dependency")

from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2FlashAttention2
from transformers.utils import is_flash_attn_2_available

from kv_compression.token_drop.monkeypatch import replace_attention
from kv_compression.token_drop.qwen2_model_impl.dynamickv_v11_2a import (
    DynamicKVV11ExactCache,
    PackedLayer,
)


class ExactCacheTest(unittest.TestCase):
    def test_group_boundaries_duplicate_slots_and_storage_bytes(self):
        positions = torch.tensor([
            [[1, 4, 1, 6, 7], [4, 2, 1, 6, 7], [2, 4, 2, 6, 7], [4, 3, 2, 6, 7]],
            [[1, 4, 1, 6, 7], [4, 2, 1, 6, 7], [0, 4, 0, 6, 7], [1, 3, 0, 6, 7]],
        ])
        native = torch.arange(2 * 2 * 8 * 4, dtype=torch.float32).view(2, 2, 8, 4)
        key = native.repeat_interleave(2, dim=1).gather(2, positions.unsqueeze(-1).expand(-1, -1, -1, 4))
        value = -key
        packed = PackedLayer.pack(key, value, positions, heads_per_group=2, prompt_length=8)
        actual_key, actual_value = packed.replay()
        self.assertTrue(torch.equal(actual_key, key))
        self.assertTrue(torch.equal(actual_value, value))
        self.assertEqual(packed.inverse.dtype, torch.int32)
        self.assertEqual(packed.inverse[0, 0, 0].item(), packed.inverse[0, 0, 2].item())

        cache = DynamicKVV11ExactCache()
        cache.prompt_length = 8
        cache.layers.append(packed)
        before = cache_snapshot(cache)
        unique = (5, 5, 5, 6)
        self.assertEqual(before["layers"][0]["group_unique_positions"], list(unique))
        self.assertEqual(before["kv_storage_bytes"], sum(unique) * 2 * 4 * native.element_size())
        self.assertEqual(before["metadata_storage_bytes"], (positions.numel() + len(unique) + 1) * 4)
        self.assertEqual(before["tail_storage_bytes"], 0)
        for step in range(2):
            tail = native[:, :, step:step + 1, :]
            key = torch.cat((key, tail.repeat_interleave(2, dim=1)), dim=2)
            value = torch.cat((value, -tail.repeat_interleave(2, dim=1)), dim=2)
            actual_key, actual_value = cache.update(tail, -tail, 0)
            self.assertTrue(torch.equal(actual_key, key))
            self.assertTrue(torch.equal(actual_value, value))
        after = cache_snapshot(cache)
        self.assertEqual(after["layers"][0]["logical_slots"], 7)
        self.assertEqual(after["tail_storage_bytes"], 2 * 2 * 2 * 2 * 4 * native.element_size())
        self.assertEqual(cache.seen_tokens, 10)

    def test_tracks_two_original_budget_rounds_and_releases_candidates(self):
        rng = torch.Generator().manual_seed(19)
        exact = DynamicKVV11ExactCache()
        keys, values, scores = [], [], []
        inputs = []
        with trace_selection(3) as original_trace:
            for layer in range(8):
                cluster = DynamicKVClusterV11(8, 4, 16, 3, layer_idx=layer)
                key = torch.randn(2, 2, 24, 8, generator=rng).repeat_interleave(3, dim=1)
                value = torch.randn(2, 2, 24, 8, generator=rng).repeat_interleave(3, dim=1)
                query = torch.randn(key.shape, generator=rng)
                inputs.append((key, query, value))
                score, _, selected_key, selected_value = cluster.budget_compute_per_layer(key, query, value, None)
                keys.append(selected_key)
                values.append(selected_value)
                scores.append(score)
                if layer % 4 == 3:
                    keys, values, _ = cluster.update_and_reset_budget(keys, values, [], scores)
        with trace_selection(3) as exact_trace:
            for layer, (key, query, value) in enumerate(inputs):
                cluster = DynamicKVClusterV11(8, 4, 16, 3, layer_idx=layer)
                exact.prefill_layer(cluster, key, query, value, 3)

        self.assertEqual(len(exact.layers), 8)
        self.assertEqual(exact.get_seq_length(), 24)
        for index, layer in enumerate(exact.layers):
            self.assertTrue(torch.equal(exact_trace.layers[index][1], original_trace.layers[index][1]))
            key, value = layer.replay()
            self.assertTrue(torch.equal(key, keys[index]))
            self.assertTrue(torch.equal(value, values[index]))
        self.assertFalse(any((exact._keys, exact._values, exact._positions, exact._scores)))

    def test_short_prompts_and_zero_budget_normalization(self):
        for length, capacity, expected in ((3, 16, 3), (4, 16, 4), (10, 4, 4), (5, 16, 5)):
            with self.subTest(length=length, capacity=capacity):
                cache = DynamicKVV11ExactCache()
                key = torch.arange(length, dtype=torch.float32).view(1, 1, length, 1).expand(1, 2, length, 1)
                with trace_selection(2) as trace:
                    for index in range(5):
                        cluster = DynamicKVClusterV11(5, 4, capacity, 3, layer_idx=index)
                        cache.prefill_layer(cluster, key, key, -key, 2)
                    self.assertEqual(len(trace.summarize()), 5)
                for layer in cache.layers:
                    restored, _ = layer.replay()
                    self.assertTrue(torch.equal(restored, key[:, :, -expected:]))
                self.assertEqual(cache.get_seq_length(), length)


class ExactQwen2Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        config = Qwen2Config(
            vocab_size=48, hidden_size=32, intermediate_size=48, num_hidden_layers=8,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=96,
            bos_token_id=1, eos_token_id=None, pad_token_id=0, use_sliding_window=False,
        )
        config.window_size = 4
        config.max_capacity_prompt = 13
        config.kernel_size = 3
        config.pooling = "maxpool"
        config.radio_max = 5
        self.model = Qwen2ForCausalLM(config).eval()
        self.model.model._attn_implementation = "flash_attention_2"
        for index, layer in enumerate(self.model.model.layers):
            attention = Qwen2FlashAttention2(config, index)
            attention.load_state_dict(layer.self_attn.state_dict())
            layer.self_attn = attention.eval()
        use_flash = is_flash_attn_2_available() and torch.cuda.get_device_capability()[0] >= 8
        self.device = torch.device("cuda" if use_flash else "cpu")
        self.model.to(self.device, dtype=torch.float16 if use_flash else torch.float32)
        self.calls = []
        calls = self.calls
        flash_forward = Qwen2FlashAttention2._flash_attention_forward

        def capture_attention(module, query, key, value, mask, query_length, **kwargs):
            calls.append((key.clone(), value.clone()))
            if use_flash:
                return flash_forward(module, query, key, value, mask, query_length, **kwargs)
            return torch.nn.functional.scaled_dot_product_attention(
                query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
                is_causal=query_length > 1,
            ).transpose(1, 2)

        flash = patch.object(Qwen2FlashAttention2, "_flash_attention_forward", capture_attention)
        flash.start()
        self.addCleanup(flash.stop)
        self.addCleanup(replace_attention, "qwen2", "fullkv")
        self.prompt = torch.arange(2, 26, device=self.device).unsqueeze(0)
        self.continuation = torch.tensor([[11, 12, 13]], device=self.device)

    def _forward_continuation(self, method, explicit_positions):
        replace_attention("qwen2", method)
        clear_request_state(self.model)
        self.calls.clear()
        output = self.model(self.prompt, use_cache=True)
        logits = [output.logits]
        cache = output.past_key_values
        for step, token in enumerate(self.continuation.split(1, dim=1)):
            position = token.new_full((1, 1), self.prompt.size(1) + step) if explicit_positions else None
            output = self.model(token, position_ids=position, past_key_values=cache, use_cache=True)
            logits.append(output.logits)
            cache = output.past_key_values
        return logits, list(self.calls), cache

    @torch.inference_mode()
    def test_model_forward_matches_v11_and_interleaves_requests(self):
        expected_logits, expected_calls, baseline = self._forward_continuation("dynamickv_v11", True)
        logits, calls, cache = self._forward_continuation("dynamickv_v11_2a", False)
        self.assertIsInstance(cache, DynamicKVV11ExactCache)
        self.assertEqual(len(calls), len(expected_calls))
        for (key, value), (expected_key, expected_value) in zip(calls, expected_calls):
            self.assertTrue(torch.equal(key, expected_key))
            self.assertTrue(torch.equal(value, expected_value))
        for actual, expected in zip(logits, expected_logits):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        original_layout = cache_snapshot(baseline)["layers"]
        packed_layout = cache_snapshot(cache)["layers"]
        self.assertEqual([x["logical_slots"] for x in original_layout], [x["logical_slots"] for x in packed_layout])

        other = self.model(self.prompt[:, :4], use_cache=True).past_key_values
        first_length = cache.get_seq_length()
        resumed = self.model(self.continuation[:, :1], past_key_values=cache, use_cache=True).past_key_values
        self.assertIs(resumed, cache)
        self.assertEqual(cache.get_seq_length(), first_length + 1)
        self.assertEqual(other.get_seq_length(), 4)
        self.assertFalse(other.layers[0].tail)

    @torch.inference_mode()
    def test_generate_and_perf_collector(self):
        kwargs = {"attention_mask": torch.ones_like(self.prompt), "max_new_tokens": 3, "do_sample": False}
        replace_attention("qwen2", "dynamickv_v11")
        expected = self.model.generate(self.prompt, **kwargs)
        replace_attention("qwen2", "dynamickv_v11_2a")
        self.assertTrue(torch.equal(self.model.generate(self.prompt, **kwargs), expected))
        collector = PerfCollector(self.model, decode_steps=3)
        perf = collector.measure(self.prompt, self.continuation)
        self.assertEqual(perf["prefill_cache"]["tail_storage_bytes"], 0)
        config = self.model.config
        head_dim = config.hidden_size // config.num_attention_heads
        native_token_bytes = 2 * config.num_key_value_heads * head_dim * self.model.lm_head.weight.element_size()
        self.assertEqual(perf["decode_cache"]["tail_storage_bytes"], config.num_hidden_layers * 3 * native_token_bytes)
        for before, after in zip(perf["prefill_cache"]["layers"], perf["decode_cache"]["layers"]):
            self.assertEqual(after["logical_slots"], before["logical_slots"] + 3)
        self.assertEqual(len(collector.diagnostics(self.prompt)), config.num_hidden_layers)


if __name__ == "__main__":
    unittest.main()
