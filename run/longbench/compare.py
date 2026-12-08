"""Read existing LongBench predictions and optional performance sidecars."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

import numpy as np

from eval import dataset2metric, length_bucket, score_sample


MIB = 1024**2
CORE_COLUMNS = (
    "run_dir", "method", "model", "dataset", "split", "kind", "bucket", "workload",
    "baseline_dir", "baseline_method", "samples", "score", "paired_n", "paired_coverage",
    "paired_delta", "paired_ci_low", "paired_ci_high", "prefill_storage_mib_mean", "decode_storage_mib_mean",
    "prefill_peak_allocated_mib_max", "decode_peak_allocated_mib_max", "prefill_ms_p50", "ttft_ms_p50",
    "decode_ms_per_token_p50", "decode_tokens_per_s_p50",
)


@dataclass
class DatasetResult:
    dataset: str
    split: str
    predictions: list
    perf: list


@dataclass
class RunResult:
    directory: Path
    method: str
    model: str | None
    revision: str | None
    environment: dict
    datasets: dict


def read_jsonl(path):
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            rows.append(row)
    return rows


def model_from_prefix(directory, method):
    parts = directory.name.rsplit("_", 4)
    suffix = f"_{method}"
    if len(parts) == 5 and parts[0].endswith(suffix):
        return parts[0][:-len(suffix)]
    return None


def check_unique(rows, key_fn, path):
    seen = set()
    for row in rows:
        if row.get("_id") is None:
            continue
        key = key_fn(row)
        if key in seen:
            raise ValueError(f"Duplicate _id/measurement key {key!r} in {path}")
        seen.add(key)


def measurement_key(row):
    return (row.get("_id"), row.get("workload", "longbench"), row.get("input_tokens"),
            row.get("decode_steps"), row.get("prompt_sha256"), row.get("continuation_sha256"))


def load_runs(directory, longbench_e=False):
    manifest_path = directory / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    runs = {}
    for dataset_dir in sorted(path for path in directory.iterdir() if path.is_dir()):
        files = {path.stem for path in dataset_dir.glob("*.json") if path.name not in {"metrics.json", "run_manifest.json"}}
        files.update(path.name.removesuffix(".perf.jsonl") for path in dataset_dir.glob("*.perf.jsonl"))
        for method in sorted(files):
            prediction_path = dataset_dir / f"{method}.json"
            perf_path = dataset_dir / f"{method}.perf.jsonl"
            predictions = read_jsonl(prediction_path)
            perf = read_jsonl(perf_path)
            if predictions and not all("pred" in row and "answers" in row for row in predictions):
                if all("pred" not in row and "answers" not in row for row in predictions):
                    predictions = []
                else:
                    raise ValueError(f"Incomplete prediction record in {prediction_path}")
            if not predictions and not perf:
                continue
            check_unique(predictions, lambda row: row["_id"], prediction_path)
            check_unique(perf, lambda row: (*measurement_key(row), row.get("repeat", 0)), perf_path)

            dataset = dataset_dir.name
            is_extended = longbench_e or dataset.endswith("_e") or any(
                row.get("split") == "longbench-e" or str(row.get("dataset", "")).endswith("_e")
                for row in (*predictions, *perf)
            )
            split = "longbench-e" if is_extended else "longbench"
            task = dataset.removesuffix("_e") if is_extended else dataset
            if task in dataset2metric:
                for row in predictions:
                    row["score"] = score_sample(task, row["pred"], row["answers"], row.get("all_classes"))
            run_manifest = manifest if manifest.get("method", method) == method else {}
            run = runs.setdefault(method, RunResult(directory, method,
                manifest.get("model_name") or model_from_prefix(directory, method),
                manifest.get("model_revision"), run_manifest.get("environment", {}), {}))
            run.datasets[(dataset, split)] = DatasetResult(dataset, split, predictions, perf)
    models = {run.model for run in runs.values() if run.model}
    if len(models) == 1:
        for run in runs.values():
            if run.model is None:
                run.model = next(iter(models))
    return list(runs.values())


def paired_statistics(differences, bootstrap_count, seed):
    if not differences:
        return {}
    values = np.asarray(differences)
    rng = np.random.default_rng(seed)
    estimates = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(bootstrap_count)]
    lower, upper = np.quantile(estimates, (0.025, 0.975))
    return {"paired_delta": float(values.mean()), "paired_ci_low": float(lower), "paired_ci_high": float(upper)}


def paired_quality(current, baseline, bootstrap_count, seed):
    current_scores = {row["_id"]: row["score"] for row in current if row.get("_id") is not None and "score" in row}
    baseline_scores = {row["_id"]: row["score"] for row in baseline if row.get("_id") is not None and "score" in row}
    common = current_scores.keys() & baseline_scores.keys()
    differences = [100 * (current_scores[key] - baseline_scores[key]) for key in sorted(common, key=str)]
    return {
        "paired_n": len(common),
        "paired_coverage": len(common) / len(current) if current else None,
        "baseline_paired_coverage": len(common) / len(baseline) if baseline else None,
        **paired_statistics(differences, bootstrap_count, seed),
    }


def get_value(row, path):
    for key in path.split("."):
        if not isinstance(row, dict):
            return None
        row = row.get(key)
    return row if isinstance(row, (int, float)) and np.isfinite(row) else None


def values_for(rows, path):
    return [value for row in rows if (value := get_value(row, path)) is not None]


def summarize_perf(rows):
    result = {"perf_trials": len(rows), "perf_workloads": len({measurement_key(row) for row in rows})}
    for key in ("prefill_ms", "ttft_ms", "decode_ms_per_token", "decode_tokens_per_s"):
        values = values_for(rows, key)
        if values:
            for percentile in (50, 95):
                result[f"{key}_p{percentile}"] = float(np.percentile(values, percentile))
    for phase in ("prefill", "decode"):
        for field in ("storage_bytes", "payload_bytes", "kv_storage_bytes", "kv_payload_bytes",
                      "metadata_storage_bytes", "metadata_payload_bytes", "tail_storage_bytes", "tail_payload_bytes"):
            values = values_for(rows, f"{phase}_cache.{field}")
            if values:
                result[f"{phase}_{field.removesuffix('_bytes')}_mib_mean"] = mean(values) / MIB
        for field in ("start_allocated_bytes", "peak_allocated_bytes", "peak_increment_bytes"):
            values = values_for(rows, f"{phase}_memory.{field}")
            if values:
                result[f"{phase}_{field.removesuffix('_bytes')}_mib_max"] = max(values) / MIB

    cache_sizes = [(get_value(row, "prefill_cache.storage_bytes"), get_value(row, "decode_cache.storage_bytes"))
                   for row in rows]
    cache_growth = [(decode - prefill) / MIB for prefill, decode in cache_sizes if prefill is not None and decode is not None]
    if cache_growth:
        result["decode_cache_growth_mib_mean"] = mean(cache_growth)

    groups = [group for row in rows for layer in row.get("selection", []) for group in layer["groups"]]
    for key in ("query_head_topk_jaccard", "attention_coverage_mean", "attention_coverage_min",
                "history_deduplication_rate"):
        values = values_for(groups, key)
        if values:
            result[f"{key}_mean"] = mean(values)
    return result


def group_measurements(rows):
    groups = defaultdict(list)
    for row in rows:
        key = measurement_key(row)
        _, _, _, _, prompt, continuation = key
        if row.get("_id") is not None and prompt and continuation:
            groups[key].append(row)
    return groups


def retention_layout(row):
    layers = row.get("prefill_cache", {}).get("layers", [])
    return tuple(layer["logical_slots"] for layer in layers)


def compare_perf(rows, baseline_rows):
    current = group_measurements(rows)
    baseline = group_measurements(baseline_rows)
    pairs = [(current[key], baseline[key]) for key in sorted(current.keys() & baseline.keys(), key=str)]
    same_length = [a[0] for a, b in pairs
                   if retention_layout(a[0]) and retention_layout(a[0]) == retention_layout(b[0])]
    same_length_ids = {row["_id"] for row in same_length if row.get("workload", "longbench") == "longbench"}
    result = {"perf_paired_n": len(pairs), "same_layer_lengths_n": len(same_length)}
    within_budget_ids = set()
    for phase in ("prefill", "decode"):
        differences = []
        savings = []
        within_budget = 0
        for a, b in pairs:
            current_bytes = values_for(a, f"{phase}_cache.storage_bytes")
            baseline_bytes = values_for(b, f"{phase}_cache.storage_bytes")
            if not current_bytes or not baseline_bytes or not mean(baseline_bytes):
                continue
            difference = mean(current_bytes) - mean(baseline_bytes)
            differences.append(difference / MIB)
            saving = -100 * difference / mean(baseline_bytes)
            savings.append(saving)
            if abs(saving) <= 5:
                within_budget += 1
                if phase == "prefill" and a[0].get("workload", "longbench") == "longbench":
                    within_budget_ids.add(a[0]["_id"])
        result[f"{phase}_cache_paired_n"] = len(savings)
        result[f"{phase}_within_5pct_bytes_n"] = within_budget
        if savings:
            result[f"{phase}_cache_saved_pct_mean"] = mean(savings)
            result[f"{phase}_cache_delta_mib_mean"] = mean(differences)
    return result, within_budget_ids, same_length_ids


def run_fields(run, dataset=None):
    return {"run_dir": str(run.directory), "method": run.method, "model": run.model,
            "dataset": dataset.dataset if dataset else None, "split": dataset.split if dataset else None}


def quality_rows(run, dataset):
    score_groups = {"all": dataset.predictions}
    if dataset.split == "longbench-e":
        for bucket in ("0-4k", "4-8k", "8k+"):
            score_groups[bucket] = [row for row in dataset.predictions
                                    if row.get("length") is not None and length_bucket(row["length"]) == bucket]
    for bucket, records in score_groups.items():
        scores = values_for(records, "score")
        yield {**run_fields(run, dataset), "kind": "quality", "bucket": bucket, "samples": len(records),
               "score": round(100 * sum(scores) / len(scores), 2) if scores else None}


def performance_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        workload = row.get("workload", "longbench")
        length = row.get("input_tokens")
        if workload == "fixed":
            groups[(workload, str(length))].append(row)
        else:
            groups[(workload, "all")].append(row)
            if length is not None:
                groups[(workload, length_bucket(length))].append(row)
    return groups


def compatible_models(run, baseline):
    model_matches = run.model is None or baseline.model is None or run.model == baseline.model
    revision_matches = run.revision is None or baseline.revision is None or run.revision == baseline.revision
    return model_matches and revision_matches


def comparison_rows(run, baseline, bootstrap_count, seed):
    baseline_fields = {"baseline_dir": str(baseline.directory), "baseline_method": baseline.method}
    differences = defaultdict(list)
    for key in sorted(run.datasets.keys() & baseline.datasets.keys()):
        dataset, reference = run.datasets[key], baseline.datasets[key]
        fields = {**run_fields(run, dataset), **baseline_fields}
        if dataset.predictions and reference.predictions:
            quality = paired_quality(dataset.predictions, reference.predictions, bootstrap_count, seed)
            yield {**fields, "kind": "quality_pair", **quality}
            if "paired_delta" in quality:
                differences[dataset.split].append(quality["paired_delta"])
        if run.environment and baseline.environment and run.environment != baseline.environment:
            continue
        ref_groups = performance_groups(reference.perf)
        for (workload, bucket), group in performance_groups(dataset.perf).items():
            if (workload, bucket) not in ref_groups:
                continue
            perf, budget_ids, length_ids = compare_perf(group, ref_groups[(workload, bucket)])
            yield {**fields, "kind": "performance_pair", "workload": workload, "bucket": bucket, **perf}
            if bucket == "all":
                for kind, ids in (("equal_bytes_quality_pair", budget_ids), ("equal_length_quality_pair", length_ids)):
                    match = [row for row in dataset.predictions if row.get("_id") in ids]
                    ref = [row for row in reference.predictions if row.get("_id") in ids]
                    if match and ref:
                        quality = paired_quality(match, ref, bootstrap_count, seed)
                        yield {**fields, "kind": kind, "workload": workload, **quality}
    for split, deltas in differences.items():
        yield {**run_fields(run), **baseline_fields, "kind": "quality_pair_macro", "split": split,
               "tasks": len(deltas), "paired_delta": mean(deltas)}


def curve_samples(dataset):
    scores = {row["_id"]: row["score"] for row in dataset.predictions if row.get("_id") is not None and "score" in row}
    measurements = defaultdict(list)
    for row in dataset.perf:
        size = get_value(row, "prefill_cache.storage_bytes")
        if row.get("workload", "longbench") == "longbench" and row.get("_id") in scores and size is not None:
            measurements[(row["_id"], row.get("prompt_sha256"))].append(size)
    return {key: (scores[key[0]], mean(sizes) / MIB) for key, sizes in measurements.items()}


def curve_rows(runs):
    cohorts = defaultdict(list)
    for run in runs:
        by_split = defaultdict(dict)
        for key, dataset in run.datasets.items():
            if samples := curve_samples(dataset):
                by_split[dataset.split][key] = samples
        for split, datasets in by_split.items():
            if run.model:
                cohorts[(run.model, run.revision, split)].append((run, datasets))

    for (_, revision, split), cohort in cohorts.items():
        common_tasks = set.intersection(*(set(datasets) for _, datasets in cohort))
        common_samples = {task: set.intersection(*(set(datasets[task]) for _, datasets in cohort))
                          for task in sorted(common_tasks)}
        common_samples = {task: sorted(keys, key=str) for task, keys in common_samples.items() if keys}
        if not common_samples:
            continue
        for run, datasets in cohort:
            scores = [100 * mean(datasets[task][key][0] for key in keys) for task, keys in common_samples.items()]
            sizes = [mean(datasets[task][key][1] for key in keys) for task, keys in common_samples.items()]
            yield {**run_fields(run), "kind": "quality_cache_curve", "split": split, "model_revision": revision,
                   "tasks": len(scores), "samples": sum(map(len, common_samples.values())),
                   "score": mean(scores), "prefill_storage_mib_mean": mean(sizes)}


def build_comparison(runs, baselines, bootstrap_count, seed):
    rows = []
    for run in runs:
        split_scores = defaultdict(list)
        for dataset in run.datasets.values():
            if dataset.predictions:
                dataset_rows = list(quality_rows(run, dataset))
                rows.extend(dataset_rows)
                if dataset_rows[0]["score"] is not None:
                    split_scores[dataset.split].append(dataset_rows[0]["score"])
            for (workload, bucket), records in performance_groups(dataset.perf).items():
                rows.append({**run_fields(run, dataset), "kind": "performance", "workload": workload,
                             "bucket": bucket, **summarize_perf(records)})
        for split, scores in split_scores.items():
            rows.append({**run_fields(run), "kind": "quality_macro", "split": split,
                         "tasks": len(scores), "score": mean(scores)})
        for baseline in runs:
            if baseline is not run and baseline.method in baselines and compatible_models(run, baseline):
                rows.extend(comparison_rows(run, baseline, bootstrap_count, seed))
    rows.extend(curve_rows(runs))
    return rows


def plot_curves(rows, output):
    points = [row for row in rows if row["kind"] == "quality_cache_curve"]
    if not points:
        return False
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    cohorts = defaultdict(lambda: defaultdict(list))
    for row in points:
        cohorts[(row["model"], row["model_revision"] or "", row["split"])][row["method"]].append(
            (row["prefill_storage_mib_mean"], row["score"]))
    figure, axes = plt.subplots(len(cohorts), 1, figsize=(8, 4 * len(cohorts)), squeeze=False, constrained_layout=True)
    for axis, ((model, revision, split), methods) in zip(axes[:, 0], sorted(cohorts.items())):
        for method, values in sorted(methods.items()):
            x, y = zip(*sorted(values))
            axis.plot(x, y, marker="o", label=method)
        model_label = f"{model}@{revision[:8]}" if revision else model
        axis.set(title=f"{model_label} · {split}", xlabel="Measured prefill KV cache (MiB)", ylabel="LongBench macro score")
        axis.grid(alpha=0.2)
        axis.legend()
    figure.savefig(output)
    plt.close(figure)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_dir", nargs="+", required=True, type=Path, help="One or more existing configuration directories")
    parser.add_argument("--baseline", nargs="+", default=["dynamickv_v11", "fullkv"], help="Baseline method file names without extension")
    parser.add_argument("--longbench_e", action="store_true", help="Mark legacy directories without split labels as LongBench-E")
    parser.add_argument("--output", type=Path, help="Defaults to comparison.csv in the first configuration directory")
    parser.add_argument("--plot", action="store_true", help="Write an SVG next to the CSV when paired curve data are available")
    parser.add_argument("--bootstrap_count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_count < 1:
        parser.error("--bootstrap_count must be positive")
    try:
        directories = list(dict.fromkeys(path.resolve(strict=True) for path in args.results_dir))
        runs = [run for directory in directories for run in load_runs(directory, longbench_e=args.longbench_e)]
        if not runs:
            parser.error("No prediction or performance files found in the configuration directories")
        rows = build_comparison(runs, set(args.baseline), args.bootstrap_count, args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    output = args.output or directories[0] / "comparison.csv"
    if output.suffix.lower() != ".csv" or output.name.lower() == "results.csv":
        parser.error("Choose a separate .csv output path for the comparison")
    fieldnames = list(dict.fromkeys((*CORE_COLUMNS, *(key for row in rows for key in row))))
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")
    if args.plot:
        plot_path = output.with_suffix(".svg")
        if plot_curves(rows, plot_path):
            print(f"Wrote {plot_path}")
        else:
            print("No shared LongBench samples with both a score and measured cache size for plotting.")


if __name__ == "__main__":
    main()
