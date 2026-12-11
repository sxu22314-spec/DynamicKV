from dataclasses import dataclass
from functools import wraps

import torch
from transformers.cache_utils import Cache
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model

from ..telemetry import CacheLayer, selection_trace


@dataclass
class PackedLayer:
    key: torch.Tensor
    value: torch.Tensor
    inverse: torch.Tensor
    group_offsets: torch.Tensor
    heads_per_group: int
    tail: tuple = ()

    @classmethod
    def pack(cls, key, value, positions, heads_per_group, prompt_length):
        batch, heads, _, head_dim = key.shape
        groups = heads // heads_per_group
        group_ids = torch.arange(batch * groups, device=positions.device)
        head_groups = group_ids.repeat_interleave(heads_per_group).view(batch, heads, 1)
        # The same token position in another group or sample has different K/V.
        slot_ids = (head_groups * prompt_length + positions).flatten()
        unique_ids, inverse = torch.unique(slot_ids, return_inverse=True)
        slot_numbers = torch.arange(slot_ids.numel(), device=positions.device)
        representatives = torch.full_like(unique_ids, slot_ids.numel())
        representatives.scatter_reduce_(0, inverse, slot_numbers, reduce="amin")
        boundaries = torch.arange(batch * groups + 1, device=positions.device) * prompt_length
        offsets = torch.searchsorted(unique_ids, boundaries, out_int32=True)
        return cls(
            key.reshape(-1, head_dim).index_select(0, representatives),
            value.reshape(-1, head_dim).index_select(0, representatives),
            inverse.to(torch.int32).view_as(positions),
            offsets,
            heads_per_group,
        )

    @property
    def tail_length(self):
        return self.tail[0].size(2) if self.tail else 0

    def _replay(self, bank, tail):
        batch, heads, slots = self.inverse.shape
        groups = heads // self.heads_per_group
        head_dim = bank.size(-1)
        history = bank.index_select(0, self.inverse.flatten())
        if tail is None:
            return history.view(batch, heads, slots, head_dim)
        length = slots + tail.size(2)
        expanded = bank.new_empty((batch, groups, self.heads_per_group, length, head_dim))
        expanded[..., :slots, :].copy_(history.view(batch, groups, self.heads_per_group, slots, head_dim))
        expanded[..., slots:, :].copy_(tail.unsqueeze(2))
        return expanded.view(batch, heads, length, head_dim)

    def replay(self):
        key_tail, value_tail = self.tail or (None, None)
        return self._replay(self.key, key_tail), self._replay(self.value, value_tail)

    def append(self, key, value):
        if self.tail:
            key_tail = torch.cat((self.tail[0], key), dim=2)
            value_tail = torch.cat((self.tail[1], value), dim=2)
        else:
            key_tail = key.clone(memory_format=torch.contiguous_format)
            value_tail = value.clone(memory_format=torch.contiguous_format)
        expanded_key = self._replay(self.key, key_tail)
        expanded_value = self._replay(self.value, value_tail)
        self.tail = key_tail, value_tail
        return expanded_key, expanded_value

    def metrics(self):
        _, heads, slots = self.inverse.shape
        return CacheLayer(
            self.key,
            self.value,
            heads,
            slots + self.tail_length,
            metadata=(self.inverse, self.group_offsets),
            tail=self.tail,
            group_unique_positions=tuple(self.group_offsets.diff().tolist()),
        )


class DynamicKVV11ExactCache(Cache):
    """Request state for V11 selection and an exact, group-shared KV layout."""

    def __init__(self):
        self.prompt_length = 0
        self.layers = []
        self._keys = []
        self._values = []
        self._positions = []
        self._scores = []

    def get_seq_length(self, layer_idx=0):
        # Transformers 4.41.2 uses this length to infer the next RoPE positions.
        if layer_idx < len(self.layers):
            return self.prompt_length + self.layers[layer_idx].tail_length
        return 0

    @property
    def seen_tokens(self):
        return self.get_seq_length()

    def get_max_length(self):
        return None

    def reorder_cache(self, beam_idx):
        raise NotImplementedError("DynamicKV V11 2A supports single-sequence decoding")

    def prefill_layer(self, cluster, key, query, value, heads_per_group):
        length = key.size(2)
        window = cluster.window_size
        if window < 1 or cluster.base < 0:
            raise ValueError("DynamicKV V11 2A requires 0 < window_size <= max_capacity_prompt")
        if length <= window or cluster.base == 0:
            kept = min(length, window)
            positions = torch.arange(length - kept, length, device=key.device)
            self._positions.append(positions.expand(*key.shape[:2], kept))
            if kept < length:
                # A slice would keep the entire expanded prompt allocation alive.
                key = key[..., -kept:, :].clone(memory_format=torch.contiguous_format)
                value = value[..., -kept:, :].clone(memory_format=torch.contiguous_format)
            self._keys.append(key)
            self._values.append(value)
            trace = selection_trace()
            if trace is not None:
                scores = key.new_empty((*key.shape[:2], 0))
                trace.record(cluster.layer_idx, scores, self._positions[-1], kept)
        else:
            scores, _, candidate_key, candidate_value = cluster.budget_compute_per_layer(
                key, query, value, None, positions=self._positions
            )
            self._keys.append(candidate_key)
            self._values.append(candidate_value)
            self._scores.append(scores)
            del candidate_key, candidate_value, scores
            if cluster.layer_idx % 4 == 3:
                self._keys, self._values, _ = cluster.update_and_reset_budget(
                    self._keys, self._values, [], self._scores, positions=self._positions
                )

        if cluster.layer_idx == cluster.num_hidden_layers - 1:
            self.prompt_length = length
            self._scores.clear()
            for layer in range(cluster.num_hidden_layers):
                self.layers.append(PackedLayer.pack(
                    self._keys[layer], self._values[layer], self._positions[layer], heads_per_group, length
                ))
                # Release expanded candidates as each layer is committed.
                self._keys[layer] = self._values[layer] = self._positions[layer] = None
            self._keys.clear()
            self._values.clear()
            self._positions.clear()

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        return self.layers[layer_idx].append(key_states, value_states)

    def iter_kv_cache_metrics(self):
        for layer in self.layers:
            yield layer.metrics()


qwen2_model_forward = Qwen2Model.forward


@wraps(qwen2_model_forward)
def qwen2_model_forward_2a(
    self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
    inputs_embeds=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None,
):
    use_cache = self.config.use_cache if use_cache is None else use_cache
    output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
    if use_cache:
        if self._attn_implementation != "flash_attention_2":
            raise ValueError("DynamicKV V11 2A requires FlashAttention 2")
        if output_attentions:
            raise ValueError("DynamicKV V11 2A does not return attention weights")
        inputs = input_ids if input_ids is not None else inputs_embeds
        if inputs is not None and inputs.size(0) != 1:
            raise ValueError("DynamicKV V11 2A requires batch size 1")
        if past_key_values is None:
            # Qwen2 preserves a Cache instance and otherwise returns a legacy tuple.
            past_key_values = DynamicKVV11ExactCache()
        elif not isinstance(past_key_values, DynamicKVV11ExactCache):
            raise ValueError("DynamicKV V11 2A requires its own cache")
        if past_key_values.get_seq_length() and inputs is not None and inputs.size(1) != 1:
            raise ValueError("DynamicKV V11 2A requires one token per decode step")
    elif past_key_values is not None:
        raise ValueError("Providing a DynamicKV V11 2A cache requires use_cache=True")
    return qwen2_model_forward(
        self, input_ids, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache,
        output_attentions, output_hidden_states, return_dict,
    )
