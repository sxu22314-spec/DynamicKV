from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
from pathlib import Path
import json
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from kv_compression.token_drop.telemetry import trace_selection


@dataclass
class CacheLayer:
    key: torch.Tensor
    value: torch.Tensor
    heads: int
    logical_slots: int
    metadata: tuple = ()
    tail: tuple = ()
    group_unique_positions: tuple | None = None


def cache_layers(cache):
    adapter = getattr(cache, "iter_kv_cache_metrics", None)
    if adapter is not None:
        return list(adapter())
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        if len(cache.key_cache) != len(cache.value_cache):
            return None
        pairs = zip(cache.key_cache, cache.value_cache)
    elif hasattr(cache, "layers"):
        pairs = ((getattr(layer, "keys", None), getattr(layer, "values", None)) for layer in cache.layers)
    elif isinstance(cache, (tuple, list)):
        pairs = iter(cache)
    else:
        return None

    layers = []
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            return None
        key, value = pair
        if not (torch.is_tensor(key) and torch.is_tensor(value) and key.ndim == value.ndim == 4):
            return None
        if key.shape[:3] != value.shape[:3]:
            return None
        layers.append(CacheLayer(key, value, key.size(1), key.size(2)))
    return layers or None


def cache_snapshot(cache):
    layers = cache_layers(cache)
    if not layers:
        return {"unavailable_reason": f"Unsupported cache layout: {type(cache).__name__}"}

    layout = []
    for index, layer in enumerate(layers):
        row = {"layer": index, "heads": layer.heads, "logical_slots": layer.logical_slots,
               "key_dtype": str(layer.key.dtype), "value_dtype": str(layer.value.dtype)}
        if layer.group_unique_positions is not None:
            row["group_unique_positions"] = list(layer.group_unique_positions)
        layout.append(row)

    # Charge storage shared across categories only once, in this order.
    categories = {
        "kv": (tensor for layer in layers for tensor in (layer.key, layer.value)),
        "metadata": (tensor for layer in layers for tensor in layer.metadata),
        "tail": (tensor for layer in layers for tensor in layer.tail),
    }
    result = {"layers": layout}
    seen = set()
    for category, tensors in categories.items():
        payload_bytes = 0
        storage_bytes = 0
        for tensor in tensors:
            payload_bytes += tensor.numel() * tensor.element_size()
            storage = tensor.untyped_storage()
            identity = (storage.device, storage.data_ptr())
            if storage.nbytes() and identity not in seen:
                storage_bytes += storage.nbytes()
                seen.add(identity)
        result[f"{category}_payload_bytes"] = payload_bytes
        result[f"{category}_storage_bytes"] = storage_bytes
    result["storage_bytes"] = sum(result[f"{category}_storage_bytes"] for category in categories)
    result["payload_bytes"] = sum(result[f"{category}_payload_bytes"] for category in categories)
    return result


def clear_request_state(model):
    modules = set()
    for layer in model.modules():
        if hasattr(layer, "kv_seq_len"):
            layer.kv_seq_len = 0
        module = getattr(layer.forward, "__module__", "")
        if module.startswith("kv_compression.token_drop.") and module.endswith(".dynamickv_v11"):
            modules.add(module)
    # V11 keeps these references until layer zero of the next request.
    for module in modules:
        for name in ("budget_indices", "budget_k_cache", "budget_v_cache",
                     "budget_kv_cur_arrange", "advance_attn_cache", "total_gather_indices"):
            entries = getattr(sys.modules[module], name, None)
            if isinstance(entries, list):
                entries.clear()


def start_phase(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        start_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        start_bytes = None
    return perf_counter(), start_bytes


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def phase_memory(device, start_bytes):
    if start_bytes is None:
        return {}
    peak_bytes = torch.cuda.max_memory_allocated(device)
    return {"start_allocated_bytes": start_bytes, "peak_allocated_bytes": peak_bytes,
            "peak_increment_bytes": peak_bytes - start_bytes}


@contextmanager
def last_token_logits(model):
    """Prefill 只需要最后一个 token 的 logits，跳过全量 vocab 投影。"""
    head = model.lm_head

    class _LastTokenHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = head.weight
        def forward(self, hidden):
            return head(hidden[:, -1:, :])

    model.lm_head = _LastTokenHead()
    try:
        yield
    finally:
        model.lm_head = head

class PerfCollector:
    def __init__(self, model, decode_steps=128):
        self.model = model
        self.decode_steps = decode_steps
        self.has_cache_position = "cache_position" in signature(model.forward).parameters

    def forward(self, ids, positions, cache=None):
        kwargs = {"cache_position": positions} if self.has_cache_position else {}
        return self.model(input_ids=ids, position_ids=positions.unsqueeze(0), past_key_values=cache,
                          use_cache=True, return_dict=True, **kwargs)

    @torch.inference_mode()
    def measure(self, ids, continuation):
        clear_request_state(self.model)
        device = ids.device
        length = ids.size(-1)
        positions = torch.arange(length + self.decode_steps, device=device)
        start, prefill_start_bytes = start_phase(device)
        with last_token_logits(self.model):  
            first = self.forward(ids, positions[:length])
        synchronize(device)
        prefill_ms = (perf_counter() - start) * 1000
        first_token = first.logits[:, -1, :].argmax(dim=-1)
        synchronize(device)
        ttft_ms = (perf_counter() - start) * 1000
        prefill_memory = phase_memory(device, prefill_start_bytes)
        cache = first.past_key_values
        if cache is None:
            raise ValueError("Performance measurement requires a model that returns a KV cache")
        del first, first_token
        prefill_cache = cache_snapshot(cache)

        start, decode_start_bytes = start_phase(device)
        for step in range(self.decode_steps):
            position = length + step
            output = self.forward(continuation[:, step:step + 1], positions[position:position + 1], cache)
            cache = output.past_key_values
            if cache is None:
                raise ValueError(f"Model stopped returning a KV cache at Decode step {step + 1}")
            del output
        synchronize(device)
        decode_seconds = perf_counter() - start
        decode_memory = phase_memory(device, decode_start_bytes)
        decode_cache = cache_snapshot(cache)
        return {"prefill_ms": prefill_ms, "ttft_ms": ttft_ms,
                "decode_ms_per_token": 1000 * decode_seconds / self.decode_steps,
                "decode_tokens_per_s": self.decode_steps / decode_seconds,
                "prefill_memory": prefill_memory, "decode_memory": decode_memory,
                "prefill_cache": prefill_cache, "decode_cache": decode_cache}

    @torch.inference_mode()
    def diagnostics(self, ids):
        config = self.model.config
        heads = getattr(config, "num_attention_heads", None)
        kv_heads = getattr(config, "num_key_value_heads", heads)
        if not heads or not kv_heads or heads % kv_heads:
            return []
        clear_request_state(self.model)
        with trace_selection(heads // kv_heads) as trace, last_token_logits(self.model):
            self.forward(ids, torch.arange(ids.size(-1), device=ids.device))
        return trace.summarize()


def token_digest(ids):
    return sha256(ids.detach().cpu().numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def benchmark_tokens(ids, length):
    if length <= ids.size(-1):
        head = length // 2
        return torch.cat((ids[:, :head], ids[:, -(length - head):]), dim=-1)
    return ids.repeat(1, (length + ids.size(-1) - 1) // ids.size(-1))[:, :length]


def continuation_tokens(ids, steps):
    tail = ids[:, -steps:]
    return tail.repeat(1, (steps + tail.size(-1) - 1) // tail.size(-1))[:, :steps]


def package_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


@contextmanager
def atomic_jsonl(path):
    stream = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    temp_path = Path(stream.name)
    try:
        with stream:
            yield stream
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_manifest(path, args, model, model_source):
    path = Path(path)
    manifest = {
        "schema_version": 1, "model_name": args.model_name, "model_source": model_source,
        "model_revision": getattr(model.config, "_commit_hash", None), "method": args.method,
        "capacity": args.max_capacity_prompts, "capacity_ratio": args.max_capacity_prompts_ratio,
        "window_size": args.window_size, "kernel_size": args.kernel_sizes, "pooling": args.pooling,
        "radio_max": args.radio_max, "decode_steps": args.perf_decode_steps,
        "warmups_per_length": args.perf_warmups, "repeats": args.perf_repeats,
        "fixed_lengths": args.perf_fixed_lengths, "seed": args.seed, "sample_method": args.sample_method,
        "max_num_examples": args.max_num_examples, "perf_max_examples": args.perf_max_examples,
        "perf_diagnostics": args.perf_diagnostics, "dataset_dir": str(Path(args.dataset_file).resolve()),
        "environment": {"gpu": torch.cuda.get_device_name(model.device), "dtype": str(model.dtype),
                        "attn_implementation": args.attn_implementation, "torch": torch.__version__,
                        "cuda": torch.version.cuda, "transformers": package_version("transformers"),
                        "flash_attn": package_version("flash-attn")},
    }
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Performance run configuration changed. Use a different --save_dir for {path.parent}")
        return
    with path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
