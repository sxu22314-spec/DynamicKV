from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import combinations
from statistics import mean

import torch


@dataclass
class CacheLayer:
    key: torch.Tensor
    value: torch.Tensor
    heads: int
    logical_slots: int
    metadata: tuple = ()
    tail: tuple = ()
    group_unique_positions: tuple | None = None


def v11_candidate_positions(history, history_length, window):
    recent = torch.arange(history_length, history_length + window, device=history.device)
    return torch.cat((history, recent.expand(*history.shape[:-1], window)), dim=-1)


def crop_v11_positions(positions, length, window):
    return torch.cat((positions[..., :length], positions[..., -window:]), dim=-1)


_selection_trace = ContextVar("dynamic_kv_selection_trace", default=None)


def selection_trace():
    return _selection_trace.get()


@contextmanager
def trace_selection(heads_per_group):
    trace = SelectionTrace(heads_per_group)
    token = _selection_trace.set(trace)
    try:
        yield trace
    finally:
        _selection_trace.reset(token)


class SelectionTrace:
    """Collect selection diagnostics in a separate, untimed prefill."""

    def __init__(self, heads_per_group):
        self.heads_per_group = heads_per_group
        self.layers = {}

    def record(self, layer, scores, positions, window, reference_positions=None):
        # Positions include the mandatory recent window at the end. A shared
        # selector can supply its own positions and the original per-head Top-K.
        self.layers[layer] = (scores, positions, window, reference_positions)

    def record_v11_candidate(self, layer, scores, history, window):
        positions = v11_candidate_positions(history, scores.size(-1), window)
        self.record(layer, scores, positions, window)

    def crop_v11_prefix(self, layer, length):
        scores, positions, window, reference = self.layers[layer]
        self.record(layer, scores, crop_v11_positions(positions, length, window), window, reference)

    def summarize(self):
        layers = []
        for layer, (scores, positions, window, reference) in sorted(self.layers.items()):
            scores = scores[0].float().cpu()
            positions = positions[0].cpu().tolist()
            if reference is not None:
                reference = reference[0].cpu().tolist()
            elif len(positions) == len(scores):
                reference = positions
            groups = []
            group_size = self.heads_per_group
            for group, start in enumerate(range(0, len(scores), group_size)):
                stop = start + group_size
                chosen = positions[start:stop] if len(positions) == len(scores) else [positions[group]] * group_size
                chosen = [[pos for pos in head if pos < scores.size(-1)] for head in chosen]
                sets = [set(head) for head in chosen]
                ref_sets = [set(pos for pos in head if pos < scores.size(-1))
                            for head in reference[start:stop]] if reference is not None else []
                similarities = [len(a & b) / len(a | b) for a, b in combinations(ref_sets, 2) if a | b]
                coverage = []
                for head_scores, retained in zip(scores[start:stop], sets):
                    total = head_scores.sum().item()
                    if total:
                        coverage.append(head_scores[sorted(retained)].sum().item() / total)
                unique = len(set().union(*sets))
                slots = sum(map(len, chosen))
                groups.append({
                    "query_head_topk_jaccard": mean(similarities) if similarities else None,
                    "attention_coverage_mean": mean(coverage) if coverage else None,
                    "attention_coverage_min": min(coverage) if coverage else None,
                    "unique_history_positions": unique,
                    "logical_history_slots": slots,
                    "history_deduplication_rate": 1 - unique / slots if slots else None,
                })
            layers.append({"layer": layer, "recent_window_tokens": window, "groups": groups})
        return layers
