import json
import random
import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from tqdm import tqdm

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kv_compression.token_drop.monkeypatch import replace_attention
from perf import (PerfCollector, atomic_jsonl, benchmark_tokens, clear_request_state,
                  continuation_tokens, last_token_logits, token_digest, write_manifest)
datasets = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", \
            "gov_report", "qmsum", "multi_news", "trec", "triviaqa", "samsum", \
            "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]


dataset2maxlen = {
    "narrativeqa": 128,
    "qasper": 128,
    "multifieldqa_en": 64,
    "multifieldqa_zh": 64,
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
    "dureader": 128,
    "gov_report": 512,
    "qmsum": 512,
    "multi_news": 512,
    "vcsum": 512,
    "trec": 64,
    "triviaqa": 32,
    "samsum": 128,
    "lsht": 64,
    "passage_count": 32,
    "passage_retrieval_en": 32,
    "passage_retrieval_zh": 32,
    "lcc": 64,
    "repobench-p": 64
}

model2prompt = {
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "multifieldqa_zh": "阅读以下文字并用中文简短回答：\n\n{context}\n\n现在请基于上面的文章回答下面的问题，只告诉我答案，不要输出任何其他字词。\n\n问题：{input}\n回答：",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "dureader": "请基于给定的文章回答下述问题。\n\n文章：{context}\n\n请基于上述文章回答下面的问题。\n\n问题：{input}\n回答：",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:",
    "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
    "vcsum": "下面有一段会议记录，请你阅读后，写一段总结，总结会议的内容。\n会议记录：\n{context}\n\n会议总结：",
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
    "lsht": "请判断给定新闻的类别，下面是一些例子。\n\n{context}\n{input}",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    "passage_retrieval_zh": "以下是若干段落文字，以及其中一个段落的摘要。请确定给定的摘要出自哪一段。\n\n{context}\n\n下面是一个摘要\n\n{input}\n\n请输入摘要所属段落的编号。答案格式必须是\"段落1\"，\"段落2\"等格式\n\n答案是：",
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
    "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n"
}


model2maxlen = {
    "llama2": 3950,
    "llama-2": 3950,
    "llama3": 7950,
    "llama-3": 7950,
    "mistral": 31500,
    "qwen2": 31500,
    "lwm": 1048576,
    "internlm": 1048576
}



def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

def build_chat(prompt):
        prompt = f"[INST] {prompt} [/INST]"
        return prompt

def configure_capacity(args, input_length):
    if args.method == "fullkv":
        return None
    capacity = args.max_capacity_prompts
    if capacity == -1:
        capacity = round(input_length * args.max_capacity_prompts_ratio)
    window = {"pyramidkv": 8, "snapkv": 32, "streamingllm": 32, "h2o": 32}.get(
        args.method, args.window_size)
    for layer in model.model.layers:
        attention = layer.attention if "internlm" in args.model_name else layer.self_attn
        attention.config.window_size = window
        attention.config.max_capacity_prompt = capacity
        attention.config.kernel_size = args.kernel_sizes
        attention.config.pooling = args.pooling
        if "dynamic" in args.method:
            attention.config.radio_max = args.radio_max
    return capacity


def profile_sample(args, collector, ids, sample_id, generated_tokens, warmed_lengths):
    if args.perf_fixed_lengths:
        workloads = (("fixed", benchmark_tokens(ids, length)) for length in args.perf_fixed_lengths)
    else:
        workloads = (("longbench", ids),)
    for workload, prompt_ids in workloads:
        length = prompt_ids.size(-1)
        capacity = configure_capacity(args, length)
        continuation = continuation_tokens(prompt_ids, args.perf_decode_steps)
        metadata = {
            "_id": sample_id, "dataset": args.dataset, "method": args.method,
            "split": "longbench-e" if args.dataset.endswith("_e") else "longbench",
            "workload": workload, "input_tokens": length, "decode_steps": args.perf_decode_steps,
            "prompt_sha256": token_digest(prompt_ids), "continuation_sha256": token_digest(continuation),
            "requested_capacity": capacity,
            "generated_tokens": generated_tokens if workload == "longbench" else None,
        }
        if length not in warmed_lengths:
            for _ in range(args.perf_warmups):
                collector.measure(prompt_ids, continuation)
            warmed_lengths.add(length)
        for repeat in range(args.perf_repeats):
            row = {**metadata, "repeat": repeat, **collector.measure(prompt_ids, continuation)}
            if repeat == 0 and args.perf_diagnostics:
                row["selection"] = collector.diagnostics(prompt_ids)
            yield row
    clear_request_state(model)


def inference_preds(args):
    print("Loading data...")
    model_max_len = getattr(model.config, "max_position_embeddings", None)
    for key in model2maxlen:
        if key in args.model_path.lower():
            model_max_len = model2maxlen[key]
    if model_max_len is None:
        raise ValueError("Could not determine maximum prompt length for this model")
    print(f"Current model {args.model_name}\tmax len {model_max_len}")
    task = args.dataset.removesuffix("_e")
    output_max_len = dataset2maxlen[task]

    with open(args.data_file, encoding="utf-8") as fp:
        test_data = [json.loads(line) for line in fp if line.strip()]
    print(f"Max Length is {max((row['length'] for row in test_data), default=0)}")
    if args.max_num_examples and len(test_data) > args.max_num_examples:
        if args.sample_method == "random":
            test_data = random.sample(test_data, args.max_num_examples)
        else:
            test_data = test_data[:args.max_num_examples]
    if args.perf_only and args.perf_max_examples is not None:
        test_data = test_data[:args.perf_max_examples]

    print("Finish loading model and tokenizer")
    args.method = args.method.lower()
    prefix_name = f"{args.model_name}_{args.method}_{args.max_capacity_prompts}_{args.window_size}_{args.kernel_sizes}_{args.pooling}"
    run_dir = Path(args.save_dir) / prefix_name
    dataset_dir = run_dir / args.dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    collector = PerfCollector(model, args.perf_decode_steps) if args.profile_perf else None
    warmed_lengths = set()
    if collector:
        if any(length > model_max_len for length in args.perf_fixed_lengths):
            raise ValueError(f"Fixed profile input exceeds model prompt limit ({model_max_len})")
        write_manifest(run_dir / "run_manifest.json", args, model, args.model_path)

    with ExitStack() as stack:
        perf_file = None
        predictions = None
        if collector:
            perf_file = stack.enter_context(atomic_jsonl(dataset_dir / f"{args.method}.perf.jsonl"))
        if not args.perf_only:
            prediction_path = dataset_dir / f"{args.method}.json"
            writer = atomic_jsonl(prediction_path) if collector else prediction_path.open("w", encoding="utf-8")
            predictions = stack.enter_context(writer)

        for i in tqdm(range(0, len(test_data), args.eval_batch_size)):
            batch = test_data[i:i + args.eval_batch_size]
            prompts = [model2prompt[task].format(**example) for example in batch]
            options = dict(padding="longest", return_tensors="pt", add_special_tokens=True)
            tokenized = tokenizer(prompts, **options).to("cuda")
            if tokenized.input_ids.size(-1) > model_max_len:
                half = model_max_len // 2
                truncated = []
                for ids, mask in zip(tokenized.input_ids, tokenized.attention_mask):
                    ids = ids[mask.bool()]
                    if len(ids) > model_max_len:
                        truncated.append(tokenizer.decode(ids[:half], skip_special_tokens=True)
                                         + tokenizer.decode(ids[-half:], skip_special_tokens=True))
                    else:
                        truncated.append(prompts[len(truncated)])
                tokenized = tokenizer(truncated, **options).to("cuda")

            input_length = tokenized.input_ids.size(-1)
            generated_tokens = None
            if predictions is not None:
                configure_capacity(args, input_length)
                generation = dict(max_new_tokens=output_max_len, num_beams=1, do_sample=False, temperature=1.0)
                if task == "samsum":
                    generation["min_length"] = input_length + 1
                    generation["eos_token_id"] = [tokenizer.eos_token_id, tokenizer.encode("\n", add_special_tokens=False)[-1]]
                with last_token_logits(model):
                    output = model.generate(**tokenized, **generation)
                generated_tokens = output.size(-1) - input_length
                answers = tokenizer.batch_decode(output[:, input_length:], skip_special_tokens=True)
                del output
                for prompt, example, answer in zip(prompts, batch, answers):
                    metadata = {key: example[key] for key in ("input", "context", "answers", "length", "dataset",
                                                               "language", "all_classes", "_id")}
                    predictions.write(json.dumps({"prompt": prompt, "pred": answer, **metadata}) + "\n")

            if perf_file is not None and (args.perf_max_examples is None or i < args.perf_max_examples):
                if predictions is not None:
                    torch.cuda.empty_cache()
                    
                for row in profile_sample(args, collector, tokenized.input_ids, batch[0]["_id"],
                                          generated_tokens, warmed_lengths):
                    perf_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if predictions is not None:
                torch.cuda.empty_cache()


def _args(parser):
    parser.add_argument("--seed", type=int, default=42, help="")
    parser.add_argument(
        "--dataset_file",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "data" / "LongBench"),
    )
    parser.add_argument("--data_file", type=str, default="")
    parser.add_argument("--save_dir", type=str, default="/DynamicKV/results_test")
    parser.add_argument("--model_name", type=str, default=None, help="if specified, we will load the model to generate the predictions.")
    parser.add_argument("--model_path", type=str, default="DynamicKV/models/Meta-Llama-3-8B-Instruct", help="if specified, we will load the model to generate the predictions.")
    parser.add_argument("--use_fast_tokenizer", type=bool, default=True, help="")
    parser.add_argument("--max_num_examples", type=int, default=None, help="maximum number of examples to evaluate per task.")
    parser.add_argument("--sample_method", type=str, default="topk", choices=["random", "topk"], help="how to sample the examples.")
    parser.add_argument("--max_new_tokens", type=int, default=None, help="")
    parser.add_argument("--eval_batch_size", type=int, default=1, help="batch size for evaluation.")
    parser.add_argument("--use_cache", type=bool, default=True, help="")
    parser.add_argument("--attn_implementation", type=str,  default="flash_attention_2", choices=["flash_attention_2", "sdpa", "eager"])
    parser.add_argument("--method", type=str,  default="dynamickv")
    parser.add_argument("--max_capacity_prompts", type=int, default=128, help="")
    parser.add_argument("--window_size", type=int, default=16, help="")
    parser.add_argument("--max_capacity_prompts_ratio", type=float, default=-1, help="")
    parser.add_argument("--use_chat_format", action="store_true", help="If given, we will use the chat format for the prompts.")
    parser.add_argument("--kernel_sizes", type=int, default=7, help="")
    parser.add_argument("--pooling", type=str, default="avgpool", help="")
    parser.add_argument("--radio_max", type=float, default=5.0, help="")
    parser.add_argument("--datasets", nargs="+", help="Evaluate the named datasets, including available _e files")
    parser.add_argument("--profile_perf", action="store_true", help="Collect performance in separate fixed-decode passes")
    parser.add_argument("--perf_only", action="store_true", help="Collect performance without writing predictions")
    parser.add_argument("--perf_decode_steps", type=int, default=128)
    parser.add_argument("--perf_repeats", type=int, default=1)
    parser.add_argument("--perf_warmups", type=int, default=1, help="Untimed repetitions for the first prompt per length")
    parser.add_argument("--perf_fixed_lengths", nargs="*", type=int, default=[], help="Profile exact synthetic lengths derived from each prompt")
    parser.add_argument("--perf_max_examples", type=int, help="Limit profiled samples per dataset")
    parser.add_argument("--perf_diagnostics", action="store_true", help="Trace selection in an extra untimed prefill")
    args = parser.parse_args()
    args.profile_perf = args.profile_perf or args.perf_only
    if args.method.lower() == "dynamickv_v11_2a":
        if args.attn_implementation != "flash_attention_2" or args.eval_batch_size != 1 or not args.use_cache:
            parser.error("DynamicKV V11 2A requires FlashAttention 2, batch size 1 and KV caching")
    if args.profile_perf:
        if args.eval_batch_size != 1 or not args.use_cache:
            parser.error("Performance profiling requires batch size 1 and KV caching")
        if args.perf_decode_steps < 1 or args.perf_repeats < 1 or args.perf_warmups < 0:
            parser.error("Set positive Decode steps/repeats and a nonnegative warmup count")
        if args.perf_max_examples is not None and args.perf_max_examples < 1:
            parser.error("--perf_max_examples must be positive")
        if any(length < 1 for length in args.perf_fixed_lengths):
            parser.error("Fixed profile lengths must be positive")
        args.perf_fixed_lengths = list(dict.fromkeys(args.perf_fixed_lengths))
    if args.max_capacity_prompts == -1 and args.max_capacity_prompts_ratio <= 0:
        parser.error("--max_capacity_prompts -1 requires a positive --max_capacity_prompts_ratio")
    if args.datasets and any(name.removesuffix("_e") not in model2prompt for name in args.datasets):
        parser.error("Every --datasets entry must have a registered prompt template")
    return args

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    
    args = _args(parser)
    
    print("--"*10)
    print(args)
    print("--"*10)
    
    set_seed(args.seed)
    
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=args.use_fast_tokenizer,
        padding_side="left",
        trust_remote_code=True
    )
    exact_dedup = args.method.lower() == "dynamickv_v11_2a"
    if exact_dedup:
        # Accelerate can bind model forwards while dispatching pretrained weights.
        replace_attention(model_type="qwen2", method=args.method)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        device_map="auto",
        use_cache=args.use_cache,
        attn_implementation=args.attn_implementation,
        trust_remote_code=True ## internlm 09.02 zxb
    )
    if args.model_name is None:
        args.model_name = Path(args.model_path).name.lower()
    if args.profile_perf and (model.device.type != "cuda" or any(p.device != model.device for p in model.parameters())):
        parser.error("Performance profiling requires the model on a single CUDA device")
    
    if exact_dedup:
        if model.config.model_type != "qwen2":
            parser.error("DynamicKV V11 2A requires a Qwen2 model")
    elif "llama" in args.model_name:
        replace_attention(model_type="llama", method=args.method.lower())
    elif "mistral" in args.model_name:
        replace_attention(model_type="mistral", method=args.method.lower())
    elif "qwen2" in args.model_name:
        replace_attention(model_type="qwen2", method=args.method.lower())
    elif "internlm" in args.model_name:
        replace_attention(model_type="internlm", method=args.method.lower())
        
        
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        
    model.eval()

    for idx, dataset in enumerate(args.datasets or datasets):
        
        print(f"Working on max_capacity_prompts {args.max_capacity_prompts} dataset {dataset} - {idx}/{len(datasets)}")
        
        args.dataset = dataset
        
        args.data_file = f"{args.dataset_file}/{args.dataset}.jsonl"
        
        inference_preds(args)
